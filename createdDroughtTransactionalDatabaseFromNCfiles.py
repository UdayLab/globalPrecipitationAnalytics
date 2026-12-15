"""Create a transactional database of drought regions from the GPCP Daily files.

Transaction : one day (or the last day of each month, with --frequency month).
Item        : a 1 x 1 degree land cell in drought on that day, written as
              Point(longitude latitude) of the cell centre.

A cell is in drought when its Standardized Precipitation Index (SPI) is at or
below a threshold. The SPI compares the precipitation accumulated over the last
--scale days with that of the same calendar day in all other years, so that
"dry" always means dry for that place and that season.

Output (tab-separated):
    <output>.csv        one transaction per line
    <output>_dates.csv  the date of each transaction, in the same order

Example:
    python3 createDroughtDB.py --scale 90 --threshold -1.0
"""
import argparse
import glob
import io
import os
import re
import zipfile

import h5py
import numpy as np
import pandas as pd
import requests
import shapely
import geopandas as gpd
from scipy.special import gammainc, ndtri
from tqdm import tqdm

LAND_URL = 'https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip'
LAND_DIR = 'landmask'
MAX_DAILY = 100.0        # mm/day; upper end of valid_range in the files
MIN_VALID = 0.75         # share of days in a window that must have data
MIN_YEARS = 20           # years needed to fit the SPI distribution


def read_precipitation(folder):
    """Return dates, cell-centre latitudes and longitudes, and precipitation (day, lat, lon)."""
    pattern = re.compile(r'_d(\d{8})_')
    files = sorted(glob.glob(os.path.join(folder, '*', '*.nc')),
                   key=lambda p: pattern.search(os.path.basename(p)).group(1))
    if not files:
        raise SystemExit(f'No .nc files found in {folder}/<year>/')
    dates = pd.to_datetime([pattern.search(os.path.basename(p)).group(1) for p in files])
    if not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise SystemExit('Days are missing or duplicated; run downloadGPCP.py again.')

    with h5py.File(files[0], 'r') as d:
        lat = d['lat_bounds'][:].mean(axis=1)   # 'latitude' holds the cell edge, not the centre
        lon = d['lon_bounds'][:].mean(axis=1)
    rain = np.empty((len(files), len(lat), len(lon)), dtype='f4')
    for i, path in enumerate(tqdm(files, desc='Reading files', unit='file')):
        with h5py.File(path, 'r') as d:
            rain[i] = d['precip'][0]
    rain[rain < 0] = np.nan                     # missing data are stored as -99999
    np.minimum(rain, MAX_DAILY, out=rain)       # cap implausible values (NaN is kept)
    lon = np.where(lon > 180, lon - 360, lon)
    return dates, lat, lon, rain


def land_mask(lat, lon):
    """Return True for the cells whose centre is on land (Natural Earth, 1:50m)."""
    shp = os.path.join(LAND_DIR, 'ne_50m_land.shp')
    if not os.path.exists(shp):
        response = requests.get(LAND_URL, timeout=60)
        response.raise_for_status()
        zipfile.ZipFile(io.BytesIO(response.content)).extractall(LAND_DIR)
    land = shapely.union_all(gpd.read_file(shp).geometry.values)
    shapely.prepare(land)
    x, y = np.meshgrid(lon, lat)
    return shapely.contains_xy(land, x, y)


def accumulate(rain, scale):
    """Precipitation over the last `scale` days; NaN if too many days are missing."""
    def window_sum(a):
        c = np.cumsum(a, axis=0, dtype='f8')
        c[scale:] -= c[:-scale].copy()
        return c
    valid = np.isfinite(rain)
    count = window_sum(valid)
    total = window_sum(np.where(valid, rain, 0))
    enough = count >= MIN_VALID * scale
    enough[:scale - 1] = False                  # the first windows are incomplete
    # Rescale, so that missing days do not count as dry days.
    result = np.full(total.shape, np.nan)
    result[enough] = np.maximum(total[enough], 0) / count[enough] * scale
    result[result < 1e-3] = 0                   # remove rounding residue of the running sum
    return result


def spi(total, dates):
    """SPI of each day and cell: a gamma distribution is fitted per calendar day and cell."""
    result = np.full(total.shape, np.nan, dtype='f4')
    month, day = dates.month.values, dates.day.values.copy()
    day[(month == 2) & (day == 29)] = 28        # 29 February is grouped with 28 February
    key = month * 100 + day
    for k in tqdm(np.unique(key), desc='Computing SPI', unit='day'):
        rows = np.where(key == k)[0]
        x = total[rows]
        ok = np.isfinite(x)
        wet = ok & (x > 0)
        n, n_wet = ok.sum(axis=0), wet.sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = np.where(wet, x, 0).sum(axis=0) / n_wet
            mean_log = np.log(np.where(wet, x, 1)).sum(axis=0) / n_wet
            a = np.log(mean) - mean_log         # Thom's maximum-likelihood approximation
            shape = (1 + np.sqrt(1 + 4 * a / 3)) / (4 * a)
            q = 1 - n_wet / n                   # probability of no precipitation at all
            p = q + (1 - q) * gammainc(shape, np.where(wet, x, 0) * shape / mean)
        p[~ok | (n < MIN_YEARS) | (n_wet < 10)] = np.nan
        result[rows] = ndtri(np.clip(p, 0.001, 0.999))
    return result


def main():
    parser = argparse.ArgumentParser(description='Create a transactional database of drought regions.')
    parser.add_argument('--input', default='files', help='folder with the <year>/*.nc files')
    parser.add_argument('--output', default='droughtDB', help='output name, without extension')
    parser.add_argument('--scale', type=int, default=90, help='accumulation period in days')
    parser.add_argument('--threshold', type=float, default=-1.0,
                        help='SPI at or below this is drought (-1 moderate, -1.5 severe, -2 extreme)')
    parser.add_argument('--frequency', choices=['day', 'month'], default='day')
    parser.add_argument('--min-annual', type=float, default=100,
                        help='skip deserts with less precipitation than this (mm/year)')
    args = parser.parse_args()

    dates, lat, lon, rain = read_precipitation(args.input)
    annual = np.nanmean(rain, axis=0) * 365.25
    keep = land_mask(lat, lon) & (annual >= args.min_annual)
    keep &= (lat > -60)[:, None]                # skip Antarctica
    rows, cols = np.where(keep)
    items = np.array([f'Point({lon[c]:g} {lat[r]:g})' for r, c in zip(rows, cols)])

    index = spi(accumulate(rain[:, rows, cols], args.scale), dates)
    defined = np.isfinite(index)
    drought = defined & (index <= args.threshold)

    use = defined.any(axis=1)
    if args.frequency == 'month':
        use &= dates.is_month_end
    use &= drought.any(axis=1)
    days = np.where(use)[0]

    with open(f'{args.output}.csv', 'w') as db, open(f'{args.output}_dates.csv', 'w') as dt:
        for i in tqdm(days, desc='Writing', unit='transaction'):
            db.write('\t'.join(items[drought[i]]) + '\n')
            dt.write(f'{dates[i]:%Y-%m-%d}\n')

    length = drought[days].sum(axis=1)
    print(f'\nTransactions       : {len(days)} ({dates[days[0]]:%Y-%m-%d} to {dates[days[-1]]:%Y-%m-%d})')
    print(f'Distinct items     : {drought[days].any(axis=0).sum()} of {len(items)} land cells')
    print(f'Transaction length : min {length.min()}, average {length.mean():.1f}, max {length.max()}')
    print(f'Undefined SPI      : {100 * (~defined[days]).mean():.2f}% of cells and days (too much missing data)')
    print(f'Saved to           : {args.output}.csv and {args.output}_dates.csv')


if __name__ == '__main__':
    main()

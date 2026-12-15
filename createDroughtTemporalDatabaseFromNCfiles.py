"""Convert a transactional database into a temporal database with relative timestamps.

Each output line is: timestamp <tab> item <tab> item ...
The first date gets timestamp 1. Later timestamps are computed from the dates (not
from the line numbers), so a skipped day or month would leave a gap in the timestamps.

Example:
    python3 createTemporalDB.py droughtDB
reads droughtDB.csv and droughtDB_dates.csv, and writes droughtDB_temporal.csv
"""
import argparse
from datetime import date


def main():
    parser = argparse.ArgumentParser(description='Create a temporal database.')
    parser.add_argument('name', help='database name without extension, e.g. droughtDB')
    parser.add_argument('--unit', choices=['day', 'month'], default='day',
                        help='time between two consecutive timestamps')
    args = parser.parse_args()

    with open(f'{args.name}_dates.csv') as f:
        dates = [date.fromisoformat(line.strip()) for line in f]
    if args.unit == 'day':
        position = [d.toordinal() for d in dates]
    else:
        position = [d.year * 12 + d.month for d in dates]
    timestamps = [p - position[0] + 1 for p in position]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise SystemExit('Timestamps are not increasing; check the dates and --unit.')

    output = f'{args.name}_temporal.csv'
    with open(f'{args.name}.csv') as db, open(output, 'w') as out:
        for timestamp, line in zip(timestamps, db, strict=True):
            out.write(f'{timestamp}\t{line}')
    print(f'{len(timestamps)} transactions, timestamps {timestamps[0]} to {timestamps[-1]}, saved to {output}')


if __name__ == '__main__':
    main()

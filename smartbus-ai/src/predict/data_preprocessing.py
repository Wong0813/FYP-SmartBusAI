"""
SmartBus UPSI — MTA Data Preprocessing
Phase 1, Step 1.1: Clean raw MTA NYC bus dataset

Execution Order: Strictly linear top-to-bottom pipeline without jumping
Input:  data/raw/mta_1706.csv
Output: data/processed/mta_cleaned.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

# Ensure standard output handles UTF-8 encoding on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def clean_mta_data(input_path: str = 'data/raw/mta_1706.csv',
                   output_path: str = 'data/processed/mta_cleaned.csv',
                   max_rows: int = 100000) -> pd.DataFrame:
    """
    Execute data cleaning pipeline in sequential order (Step 1 to Step 10).
    """
    print("=" * 60)
    print("SMARTBUS AI - MTA DATA PREPROCESSING")
    print("=" * 60)

    # ----------------------------------------------------
    # Step 1: Check file existence and load raw CSV data
    # ----------------------------------------------------
    if not os.path.exists(input_path):
        print(f"\n[ERROR] Dataset not found at: {input_path}")
        print("   Please place mta_1706.csv in directory: data/raw/")
        sys.exit(1)

    file_size_mb = os.path.getsize(input_path) / (1024 * 1024)
    print(f"\n[Step 1. Load Data] Source: {input_path} ({file_size_mb:.1f} MB)")

    if max_rows and max_rows > 0:
        print(f"   Stratified/chunked sampling ~{max_rows:,} rows across all time periods...")
        chunks = []
        chunk_iter = pd.read_csv(input_path, chunksize=250000, on_bad_lines='skip', low_memory=False)
        for idx, chunk in enumerate(chunk_iter):
            # Sample ~3% from every chunk across the whole file so all 24 hours are covered
            sampled = chunk.sample(frac=0.03, random_state=42 + idx)
            chunks.append(sampled)
        df = pd.concat(chunks, ignore_index=True)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
    else:
        print("   Reading entire dataset (may take several minutes)...")
        df = pd.read_csv(input_path, on_bad_lines='skip', low_memory=False)

    print(f"   Successfully loaded: {len(df):,} rows, {len(df.columns)} columns")

    # ----------------------------------------------------
    # Step 2: Standardize column names
    # ----------------------------------------------------
    print("\n[Step 2. Standardize Column Names]")
    rename_dict = {}
    if 'RecordedAtTime' in df.columns:
        rename_dict['RecordedAtTime'] = 'RecordedAt'
    if 'DistanceFro' in df.columns:
        rename_dict['DistanceFro'] = 'DistanceFromStop'
    if rename_dict:
        df.rename(columns=rename_dict, inplace=True)
        print(f"   Renamed columns: {rename_dict}")

    # ----------------------------------------------------
    # Step 3: Drop non-transferable NYC-specific identifier columns
    # ----------------------------------------------------
    print("\n[Step 3. Drop NYC Identifiers]")
    drop_cols = [
        'VehicleRef', 'PublishedLineName', 'DestinationRef',
        'DirectionRef', 'BlockRef', 'StopPointRef',
        'VehicleLocation.Latitude', 'VehicleLocation.Longitude'
    ]
    existing_drops = [c for c in drop_cols if c in df.columns]
    df.drop(columns=existing_drops, inplace=True)
    print(f"   Dropped {len(existing_drops)} NYC-specific columns (IDs and coordinates)")

    # ----------------------------------------------------
    # Step 4: Convert data types (timestamps and numeric distances)
    # ----------------------------------------------------
    print("\n[Step 4. Parse Timestamps & Distance]")
    # Parse timestamps into pandas datetime objects (corrupt values become NaT)
    df['RecordedAt'] = pd.to_datetime(df['RecordedAt'], errors='coerce')
    df['ExpectedArrivalTime'] = pd.to_datetime(df['ExpectedArrivalTime'], errors='coerce')

    # Convert distance to float numeric
    if 'DistanceFromStop' in df.columns:
        df['DistanceFromStop'] = pd.to_numeric(df['DistanceFromStop'], errors='coerce')

    # ----------------------------------------------------
    # Step 5: Drop rows missing critical timestamps or distance
    # ----------------------------------------------------
    print("\n[Step 5. Drop Null Values]")
    critical_cols = ['RecordedAt', 'ExpectedArrivalTime', 'DistanceFromStop']
    before_drop = len(df)
    df.dropna(subset=critical_cols, inplace=True)
    print(f"   Dropped rows with null values: {before_drop - len(df):,} rows")

    # ----------------------------------------------------
    # Step 6: Compute Target (y) —— Actual travel time in seconds
    # ----------------------------------------------------
    print("\n[Step 6. Compute Target Label: eta_seconds]")
    df['eta_seconds'] = (df['ExpectedArrivalTime'] - df['RecordedAt']).dt.total_seconds()

    # ----------------------------------------------------
    # Step 7: Filter out physical outliers
    # ----------------------------------------------------
    print("\n[Step 7. Outlier Filtering]")
    # Keep travel time between 10 seconds and 3600 seconds (1 hour), distance >= 0
    valid_mask = (df['eta_seconds'] >= 10) & (df['eta_seconds'] <= 3600) & (df['DistanceFromStop'] >= 0)
    df = df[valid_mask].copy()
    print(f"   Valid rows after filtering: {len(df):,} rows")

    # ----------------------------------------------------
    # Step 8: Compute schedule delay in seconds (with midnight wrap handling)
    # ----------------------------------------------------
    print("\n[Step 8. Compute Schedule Delay]")
    if 'ScheduledArrivalTime' in df.columns:
        # 8.1: Inner converter: turn "HH:MM:SS" into absolute seconds from midnight
        def time_to_seconds(time_str):
            if pd.isna(time_str):
                return np.nan
            parts = str(time_str).strip().split(':')
            if len(parts) >= 3:
                try:
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                except Exception:
                    return np.nan
            return np.nan

        # 8.2: Scheduled seconds from midnight
        sched_secs = df['ScheduledArrivalTime'].apply(time_to_seconds)

        # 8.3: Expected seconds from midnight
        exp_secs = (
            df['ExpectedArrivalTime'].dt.hour * 3600 +
            df['ExpectedArrivalTime'].dt.minute * 60 +
            df['ExpectedArrivalTime'].dt.second
        )

        # 8.4: Delay = Expected - Scheduled
        delay_sec = exp_secs - sched_secs

        # 8.5: Midnight wrap-around correction (handles 23:59 to 00:01 across midnight)
        delay_sec = np.where(delay_sec < -43200, delay_sec + 86400, delay_sec)
        delay_sec = np.where(delay_sec > 43200, delay_sec - 86400, delay_sec)

        df['delay_seconds'] = delay_sec
        # 8.6: Fill missing delays with median
        median_delay = df['delay_seconds'].median()
        df['delay_seconds'] = df['delay_seconds'].fillna(median_delay if not np.isnan(median_delay) else 0.0)
    else:
        df['delay_seconds'] = 0.0

    # ----------------------------------------------------
    # Step 9: Encode categorical proximity text to integers (0 ~ 4)
    # ----------------------------------------------------
    print("\n[Step 9. Encode Proximity Text]")
    if 'ArrivalProximityText' in df.columns:
        proximity_map = {
            'at stop': 0,
            'approaching': 1,
            '< 1 stop away': 2,
            '1 stop away': 3,
            '2 stops away': 4,
        }
        df['proximity_code'] = df['ArrivalProximityText'].astype(str).str.lower().str.strip().map(
            proximity_map
        ).fillna(3).astype(int)
    else:
        df['proximity_code'] = 3

    # ----------------------------------------------------
    # Step 10: Export cleaned dataset to disk
    # ----------------------------------------------------
    print("\n[Step 10. Export Cleaned CSV]")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print("=" * 60)
    print("[SUCCESS] MTA PREPROCESSING COMPLETE")
    print(f"   Output file:  {output_path}")
    print(f"   Clean rows:   {len(df):,}")
    print(f"   Avg distance: {df['DistanceFromStop'].mean():.1f} m")
    print(f"   Avg ETA:      {df['eta_seconds'].mean() / 60:.1f} minutes")
    print(f"   Avg Delay:    {df['delay_seconds'].mean() / 60:.1f} minutes")
    print("=" * 60)

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Clean MTA Raw Bus Data")
    parser.add_argument('--input', default='data/raw/mta_1706.csv', help='Raw CSV path')
    parser.add_argument('--output', default='data/processed/mta_cleaned.csv', help='Output clean CSV path')
    parser.add_argument('--rows', type=int, default=100000, help='Sample rows (default 100,000; 0 for all)')
    args = parser.parse_args()

    clean_mta_data(args.input, args.output, max_rows=args.rows)


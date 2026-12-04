"""
SmartBus UPSI — Feature Engineering Pipeline
Phase 1, Step 1.2: Extract ML-ready features from cleaned MTA data

Execution Order: Strictly linear top-to-bottom pipeline without jumping
Input:  data/processed/mta_cleaned.csv
Output: data/processed/mta_features.csv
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


def build_features(input_path: str = 'data/processed/mta_cleaned.csv',
                   output_path: str = 'data/processed/mta_features.csv') -> pd.DataFrame:
    """
    Execute feature extraction in sequential order (Step 1 to Step 8).
    """
    print("=" * 60)
    print("SMARTBUS AI — FEATURE ENGINEERING")
    print("=" * 60)

    # ----------------------------------------------------
    # Step 1: Check input file existence and load cleaned data
    # ----------------------------------------------------
    if not os.path.exists(input_path):
        print(f"\n[ERROR] Input dataset not found: {input_path}")
        print("   Please run data_preprocessing.py first!")
        sys.exit(1)

    print(f"\n[Step 1. Load Data] Reading from: {input_path}")
    df = pd.read_csv(input_path, parse_dates=['RecordedAt'])
    print(f"   Successfully loaded: {len(df):,} rows")

    # ----------------------------------------------------
    # Step 2: Temporal features (Time of day, Day of week, Cyclic encoding)
    # ----------------------------------------------------
    print("\n[Step 2. Temporal Features]")
    df['hour'] = df['RecordedAt'].dt.hour
    df['minute'] = df['RecordedAt'].dt.minute
    df['day_of_week'] = df['RecordedAt'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # Rush hour indicator: morning (7-9 AM) and evening (4-6 PM)
    df['is_rush_hour'] = df['hour'].apply(
        lambda h: 1 if h in [7, 8, 9, 16, 17, 18] else 0
    )

    # Time period categorizer: 0=Morning, 1=Midday, 2=Afternoon, 3=Evening, 4=Night
    def assign_time_period(h):
        if 6 <= h < 10:
            return 0
        elif 10 <= h < 14:
            return 1
        elif 14 <= h < 17:
            return 2
        elif 17 <= h < 21:
            return 3
        return 4

    df['time_period'] = df['hour'].apply(assign_time_period)

    # Cyclic sine/cosine encoding θ=2π×hour/ 24 (ensures 23:00 and 00:00 are recognized as adjacent)
    df['hour_sin'] = np.sin(2.0 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2.0 * np.pi * df['hour'] / 24.0)
    df['dow_sin'] = np.sin(2.0 * np.pi * df['day_of_week'] / 7.0)
    df['dow_cos'] = np.cos(2.0 * np.pi * df['day_of_week'] / 7.0)

    print(f"   Hour range: {df['hour'].min()} - {df['hour'].max()}")
    print(f"   Weekend ratio: {df['is_weekend'].mean():.1%}")
    print(f"   Rush hour ratio: {df['is_rush_hour'].mean():.1%}")

    # ----------------------------------------------------
    # Step 3: Spatial features (Distance conversion and log transform)
    # ----------------------------------------------------
    print("\n[Step 3. Spatial Features]")
    if 'DistanceFromStop' in df.columns:
        df['distance_km'] = df['DistanceFromStop'] / 1000.0
    else:
        df['distance_km'] = 0.5

    # Log1p transform to smooth out right-skewed long-tail travel distances
    df['log_distance'] = np.log1p(df['distance_km'])

    # Multi-scale distance buckets (0: ultra-short to 5: long distance)
    df['distance_bucket'] = pd.cut(
        df['distance_km'],
        bins=[-0.001, 0.3, 0.8, 1.5, 3.0, 10.0, float('inf')],
        labels=[0, 1, 2, 3, 4, 5],
        include_lowest=True
    ).fillna(0).astype(int)

    print(f"   Distance range: {df['distance_km'].min():.2f} - {df['distance_km'].max():.2f} km")
    print(f"   Average distance: {df['distance_km'].mean():.2f} km")

    # ----------------------------------------------------
    # Step 4: Delay features (Schedule deviation metrics)
    # ----------------------------------------------------
    print("\n[Step 4. Delay Features]")
    if 'delay_seconds' not in df.columns:
        df['delay_seconds'] = 0.0

    df['delay_seconds'] = df['delay_seconds'].fillna(0.0)
    df['delay_minutes'] = df['delay_seconds'] / 60.0
    df['is_delayed'] = (df['delay_seconds'] > 120).astype(int)  # >2 min delay

    # Delay severity buckets: 0=Early, 1=On-time, 2=Slight, 3=Moderate, 4=Severe
    df['delay_bucket'] = pd.cut(
        df['delay_seconds'],
        bins=[-float('inf'), -60, 60, 180, 600, float('inf')],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).fillna(1).astype(int)

    print(f"   On-time ratio (<2 min): {(1 - df['is_delayed'].mean()):.1%}")
    print(f"   Delayed ratio (>2 min): {df['is_delayed'].mean():.1%}")

    # ----------------------------------------------------
    # Step 5: Proximity features (Discrete stop closeness level)
    # ----------------------------------------------------
    print("\n[Step 5. Proximity Features]")
    if 'proximity_code' not in df.columns:
        df['proximity_code'] = 3

    # ----------------------------------------------------
    # Step 6: Interaction cross-features (Combined effects)
    # ----------------------------------------------------
    print("\n[Step 6. Interaction Cross-Features]")
    # Distance scaled by rush hour status (traffic congestion penalty)
    df['dist_x_rush'] = df['distance_km'] * df['is_rush_hour']

    # Distance scaled by daily time period
    df['dist_x_period'] = df['distance_km'] * df['time_period']

    # Implied physical speed in km/h (capped to reasonable 0-80 km/h)
    if 'eta_seconds' in df.columns:
        df['implied_speed_kmh'] = np.where(
            df['eta_seconds'] > 0,
            (df['distance_km'] / df['eta_seconds']) * 3600.0,
            0.0
        )
        df['implied_speed_kmh'] = df['implied_speed_kmh'].clip(0.0, 80.0)

    # ----------------------------------------------------
    # Step 7: Feature matrix assembly and null value pruning
    # ----------------------------------------------------
    print("\n[Step 7. Feature Matrix Assembly]")
    feature_cols = [
        # Spatial (3)
        'distance_km', 'log_distance', 'distance_bucket',
        # Temporal (9)
        'hour', 'minute', 'day_of_week',
        'is_weekend', 'is_rush_hour', 'time_period',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
        # Proximity (1)
        'proximity_code',
        # Delay (4)
        'delay_seconds', 'delay_minutes', 'is_delayed', 'delay_bucket',
        # Interactions (2)
        'dist_x_rush', 'dist_x_period'
    ]

    target_col = 'eta_seconds'
    available_columns = [c for c in feature_cols if c in df.columns]

    if target_col in df.columns:
        available_columns.append(target_col)
    if 'implied_speed_kmh' in df.columns:
        available_columns.append('implied_speed_kmh')

    result = df[available_columns].copy()
    rows_before = len(result)
    result.dropna(inplace=True)

    # ----------------------------------------------------
    # Step 8: Export processed features to CSV
    # ----------------------------------------------------
    print("\n[Step 8. Export Features]")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result.to_csv(output_path, index=False)

    print("=" * 60)
    print("[SUCCESS] FEATURE ENGINEERING COMPLETE")
    print(f"   Output:    {output_path}")
    print(f"   Rows:      {len(result):,} (dropped {rows_before - len(result):,} null rows)")
    print(f"   Features:  {len(available_columns) - 1} input columns")
    print(f"   Target:    {target_col}")
    print("=" * 60)

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build ML Features for ETA Prediction")
    parser.add_argument('--input', default='data/processed/mta_cleaned.csv', help='Cleaned CSV path')
    parser.add_argument('--output', default='data/processed/mta_features.csv', help='Output feature CSV path')
    args = parser.parse_args()

    build_features(input_path=args.input, output_path=args.output)


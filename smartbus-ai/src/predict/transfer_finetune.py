"""
SmartBus UPSI — Cross-Domain Transfer Learning Fine-Tuning
Adapts the MTA pre-trained XGBoost model to local UPSI campus operational conditions.

Execution Order: Strictly linear top-to-bottom pipeline without jumping
Input:  models/xgboost_eta_model.pkl
        data/processed/upsi_campus_dataset.csv
Output: models/xgboost_eta_upsi.pkl
        models/transfer_comparison_metrics.json
        notebooks/transfer_comparison.png
"""

import os
import sys
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Ensure standard output handles UTF-8 encoding on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_transfer_finetune(base_model_path: str = 'models/xgboost_eta_model.pkl',
                          local_data_path: str = 'data/processed/upsi_campus_dataset.csv',
                          output_model_path: str = 'models/xgboost_eta_upsi.pkl'):
    """
    Execute transfer learning pipeline in sequential order (Step 1 to Step 8).
    """
    print("=" * 60)
    print("SMARTBUS AI - CROSS-DOMAIN TRANSFER LEARNING")
    print("=" * 60)

    # ----------------------------------------------------
    # Step 1: Verify and load pre-trained MTA base model & feature schema
    # ----------------------------------------------------
    if not os.path.exists(base_model_path):
        print(f"\n[ERROR] Pre-trained base model not found: {base_model_path}")
        print("   Please train the base model first using train_eta_model.py!")
        sys.exit(1)

    features_path = base_model_path.replace('.pkl', '_features.pkl')
    if not os.path.exists(features_path):
        print(f"\n[ERROR] Feature schema not found: {features_path}")
        sys.exit(1)

    feature_cols = joblib.load(features_path)
    base_model = joblib.load(base_model_path)
    print(f"\n[Step 1. Load Pre-Trained Model] Loaded {len(feature_cols)} feature schema")

    # ----------------------------------------------------
    # Step 2: Load local UPSI campus operational dataset
    # ----------------------------------------------------
    if not os.path.exists(local_data_path):
        print(f"\n[ERROR] UPSI campus dataset not found: {local_data_path}")
        print("   Please run generate_upsi_simulation.py or upsi_data_collector.py first!")
        sys.exit(1)

    print(f"\n[Step 2. Load Campus Data] Reading from: {local_data_path}")
    df_upsi = pd.read_csv(local_data_path)
    print(f"   Loaded: {len(df_upsi):,} rows")

    # ----------------------------------------------------
    # Step 3: Extract and align 20-dimensional features matching base model
    # ----------------------------------------------------
    print("\n[Step 3. Align Feature Schema]")
    df_upsi['timestamp'] = pd.to_datetime(df_upsi['timestamp'])
    hour = df_upsi['timestamp'].dt.hour
    minute = df_upsi['timestamp'].dt.minute
    dow = df_upsi['timestamp'].dt.dayofweek
    is_weekend = (dow >= 5).astype(int)
    is_rush = hour.apply(lambda h: 1 if h in [7, 8, 9, 16, 17, 18] else 0)

    dist_km = df_upsi['distance_to_next_km'].fillna(0.5)
    delay_sec = df_upsi['delay_seconds'].fillna(0.0)

    feats = pd.DataFrame(index=df_upsi.index)
    feats['distance_km'] = dist_km
    feats['log_distance'] = np.log1p(dist_km)
    feats['distance_bucket'] = pd.cut(
        dist_km,
        bins=[-0.001, 0.3, 0.8, 1.5, 3.0, 10.0, float('inf')],
        labels=[0, 1, 2, 3, 4, 5],
        include_lowest=True
    ).fillna(0).astype(int)

    feats['hour'] = hour
    feats['minute'] = minute
    feats['day_of_week'] = dow
    feats['is_weekend'] = is_weekend
    feats['is_rush_hour'] = is_rush
    feats['time_period'] = hour.apply(lambda h: 0 if 6 <= h < 10 else (1 if 10 <= h < 14 else (2 if 14 <= h < 17 else (3 if 17 <= h < 21 else 4))))
    feats['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0)
    feats['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0)
    feats['dow_sin'] = np.sin(2.0 * np.pi * dow / 7.0)
    feats['dow_cos'] = np.cos(2.0 * np.pi * dow / 7.0)
    feats['proximity_code'] = np.where(dist_km < 0.2, 0, np.where(dist_km < 0.5, 1, np.where(dist_km < 1.0, 2, np.where(dist_km < 2.0, 3, 4))))
    feats['delay_seconds'] = delay_sec
    feats['delay_minutes'] = delay_sec / 60.0
    feats['is_delayed'] = (delay_sec > 120).astype(int)
    feats['delay_bucket'] = pd.cut(
        delay_sec,
        bins=[-float('inf'), -60, 60, 180, 600, float('inf')],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).fillna(1).astype(int)
    feats['dist_x_rush'] = dist_km * is_rush
    feats['dist_x_period'] = dist_km * feats['time_period']

    # Select only matching feature columns
    X = feats[feature_cols]
    y = df_upsi['eta_seconds']
    print(f"   Extracted {len(X.columns)} aligned feature columns")

    # ----------------------------------------------------
    # Step 4: Split UPSI dataset for transfer evaluation (75% train, 25% test)
    # ----------------------------------------------------
    print("\n[Step 4. Train/Test Split]")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    print(f"   Train samples: {len(X_train):,}")
    print(f"   Test samples:  {len(X_test):,}")

    # ----------------------------------------------------
    # Step 5: Evaluate Zero-Shot Baseline (Base model directly on UPSI)
    # ----------------------------------------------------
    print("\n[Step 5. Zero-Shot Baseline Evaluation (Before Fine-tuning)]")
    y_pred_zero_shot = base_model.predict(X_test)
    mae_base = mean_absolute_error(y_test, y_pred_zero_shot)
    rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_zero_shot))
    r2_base = r2_score(y_test, y_pred_zero_shot)

    print(f"   Zero-shot MAE  = {mae_base:.1f} s ({mae_base / 60.0:.2f} min)")
    print(f"   Zero-shot RMSE = {rmse_base:.1f} s")
    print(f"   Zero-shot R2   = {r2_base:.4f}")

    # ----------------------------------------------------
    # Step 6: Fine-tune XGBoost model with campus domain adaptation
    # ----------------------------------------------------
    print("\n[Step 6. Fine-Tuning XGBoost with Campus Data]")
    finetuned_model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42
    )

    # Continue training from the pre-trained base model booster
    finetuned_model.fit(X_train, y_train, xgb_model=base_model.get_booster())

    # ----------------------------------------------------
    # Step 7: Evaluate fine-tuned model & compute error reduction
    # ----------------------------------------------------
    print("\n[Step 7. Fine-Tuned Model Evaluation (After Fine-tuning)]")
    y_pred_tuned = finetuned_model.predict(X_test)
    mae_tuned = mean_absolute_error(y_test, y_pred_tuned)
    rmse_tuned = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
    r2_tuned = r2_score(y_test, y_pred_tuned)

    print(f"   Fine-tuned MAE  = {mae_tuned:.1f} s ({mae_tuned / 60.0:.2f} min)")
    print(f"   Fine-tuned RMSE = {rmse_tuned:.1f} s")
    print(f"   Fine-tuned R2   = {r2_tuned:.4f}")

    improvement_pct = ((mae_base - mae_tuned) / mae_base) * 100.0
    print(f"   Error reduction: {improvement_pct:.1f}% accuracy improvement!")

    # ----------------------------------------------------
    # Step 8: Export fine-tuned model and performance comparison
    # ----------------------------------------------------
    print("\n[Step 8. Export Model and Comparison Metrics]")
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    joblib.dump(finetuned_model, output_model_path)
    joblib.dump(feature_cols, output_model_path.replace('.pkl', '_features.pkl'))
    print(f"   Saved adapted model: {output_model_path}")

    # Comparison metrics JSON
    comparison_metrics = {
        "base_model_zero_shot": {
            "mae_seconds": round(mae_base, 2),
            "rmse_seconds": round(rmse_base, 2),
            "r2_score": round(r2_base, 4)
        },
        "upsi_finetuned_model": {
            "mae_seconds": round(mae_tuned, 2),
            "rmse_seconds": round(rmse_tuned, 2),
            "r2_score": round(r2_tuned, 4)
        },
        "error_reduction_percent": round(improvement_pct, 2)
    }

    metrics_path = 'models/transfer_comparison_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(comparison_metrics, f, indent=2)
    print(f"   Saved comparison metrics: {metrics_path}")

    # Comparison bar chart
    os.makedirs('notebooks', exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_labels = ['MAE (seconds)', 'RMSE (seconds)']
    base_vals = [mae_base, rmse_base]
    tuned_vals = [mae_tuned, rmse_tuned]

    x = np.arange(len(metrics_labels))
    width = 0.35

    rects1 = ax.bar(x - width / 2, base_vals, width, label='MTA Base Model (Zero-shot)', color='#94A3B8')
    rects2 = ax.bar(x + width / 2, tuned_vals, width, label='UPSI Fine-Tuned Model', color='#10B981')

    ax.set_ylabel('Error in Seconds (Lower is better)')
    ax.set_title(f'Transfer Learning: Base vs Fine-Tuned (R2: {r2_tuned:.3f})')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.legend()

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}s', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    plt.tight_layout()
    chart_path = 'notebooks/transfer_comparison.png'
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"   Saved comparison chart:   {chart_path}")

    print("=" * 60)
    print("[SUCCESS] CROSS-DOMAIN TRANSFER LEARNING COMPLETE")
    print(f"   Model:   {output_model_path}")
    print(f"   Metrics: {metrics_path}")
    print(f"   Chart:   {chart_path}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Cross-Domain Transfer Fine-Tuning")
    parser.add_argument('--base', default='models/xgboost_eta_model.pkl', help='Base model path')
    parser.add_argument('--data', default='data/processed/upsi_campus_dataset.csv', help='Campus dataset path')
    parser.add_argument('--output', default='models/xgboost_eta_upsi.pkl', help='Output model path')
    args = parser.parse_args()

    run_transfer_finetune(base_model_path=args.base, local_data_path=args.data, output_model_path=args.output)


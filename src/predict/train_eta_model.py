"""
SmartBus UPSI — XGBoost ETA Prediction Model Training
Phase 2: Train, evaluate, and save the ETA prediction model

Execution Order: Strictly linear top-to-bottom pipeline without jumping
Input:  data/processed/mta_features.csv
Output: models/xgboost_eta_model.pkl
        models/xgboost_eta_model_metrics.json
        models/xgboost_eta_model_features.pkl
        notebooks/*.png
"""

import os
import sys
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Ensure stdout handles UTF-8 encoding on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import matplotlib
matplotlib.use('Agg')  # Non-interactive background rendering
import matplotlib.pyplot as plt


def train_xgboost_eta(data_path: str = 'data/processed/mta_features.csv',
                      model_path: str = 'models/xgboost_eta_model.pkl',
                      quick_mode: bool = False):
    """
    Execute XGBoost training pipeline in sequential order (Step 1 to Step 7).
    """
    print("=" * 60)
    print("SMARTBUS AI - XGBOOST ETA MODEL TRAINING")
    print("=" * 60)

    # ----------------------------------------------------
    # Step 1: Check input file existence and load feature dataset
    # ----------------------------------------------------
    if not os.path.exists(data_path):
        print(f"\n[ERROR] Feature dataset not found: {data_path}")
        print("   Please run feature_engineering.py first!")
        sys.exit(1)

    print(f"\n[Step 1. Load Data] Reading features from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"   Successfully loaded: {len(df):,} rows")

    # ----------------------------------------------------
    # Step 2: Separate features (X) and target variable (y)
    # ----------------------------------------------------
    print("\n[Step 2. Feature and Target Separation]")
    target_col = 'eta_seconds'
    exclude_cols = [target_col, 'implied_speed_kmh']  # Exclude target and leakage columns
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols]
    y = df[target_col]

    print(f"   Input features: {len(feature_cols)} columns")
    print(f"   Target column:  {target_col}")
    print(f"   Target range:   {y.min():.0f}s - {y.max():.0f}s (Mean: {y.mean():.0f}s)")

    # ----------------------------------------------------
    # Step 3: Split dataset into Training (80%) and Test (20%) sets
    # ----------------------------------------------------
    print("\n[Step 3. Train/Test Split]")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Training set: {len(X_train):,} samples")
    print(f"   Testing set:  {len(X_test):,} samples")

    # ----------------------------------------------------
    # Step 4: Hyperparameter tuning with GridSearchCV & model fit
    # ----------------------------------------------------
    print("\n[Step 4. Model Training & Hyperparameter Tuning]")
    if quick_mode:
        param_grid = {
            'n_estimators':     [100, 150],
            'max_depth':        [4, 6],
            'learning_rate':    [0.1],
            'subsample':        [0.85],
        }
        cv_folds = 3
    else:
        param_grid = {
            'n_estimators':     [150, 250],
            'max_depth':        [5, 7],
            'learning_rate':    [0.08, 0.15],
            'subsample':        [0.85],
            'colsample_bytree': [0.85],
        }
        cv_folds = 3

    total_combinations = 1
    for values in param_grid.values():
        total_combinations *= len(values)
    print(f"   GridSearchCV: {total_combinations} combinations x {cv_folds}-fold CV")
    print(f"   Total fit iterations: {total_combinations * cv_folds}")

    base_regressor = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )

    grid_search = GridSearchCV(
        base_regressor,
        param_grid,
        cv=cv_folds,
        scoring='neg_mean_absolute_error',
        verbose=1,
        n_jobs=-1
    )

    print("   Starting model fit...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"\n   [Optimal Parameters]: {grid_search.best_params_}")
    print(f"   [Best CV MAE]:       {-grid_search.best_score_:.1f} seconds")

    # ----------------------------------------------------
    # Step 5: Test set evaluation and metrics calculation
    # ----------------------------------------------------
    print("\n[Step 5. Test Set Evaluation]")
    y_pred = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1.0))) * 100.0

    print("=" * 45)
    print("   TEST SET EVALUATION METRICS")
    print("=" * 45)
    print(f"   MAE  = {mae:.1f} seconds ({mae / 60.0:.2f} minutes)")
    print(f"   RMSE = {rmse:.1f} seconds ({rmse / 60.0:.2f} minutes)")
    print(f"   R2   = {r2:.4f}")
    print(f"   MAPE = {mape:.1f}%")
    print("=" * 45)

    # Save metrics dictionary as JSON
    metrics = {
        'mae_seconds': round(mae, 2),
        'mae_minutes': round(mae / 60.0, 2),
        'rmse_seconds': round(rmse, 2),
        'r2_score': round(r2, 4),
        'mape_percent': round(mape, 2),
        'best_params': grid_search.best_params_,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'feature_count': len(feature_cols),
        'features': feature_cols,
    }

    metrics_path = model_path.replace('.pkl', '_metrics.json')
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"   Metrics saved to: {metrics_path}")

    # ----------------------------------------------------
    # Step 6: Export trained model and feature schema
    # ----------------------------------------------------
    print("\n[Step 6. Model Export]")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)

    features_path = model_path.replace('.pkl', '_features.pkl')
    joblib.dump(feature_cols, features_path)

    print(f"   Trained model:  {model_path}")
    print(f"   Feature schema: {features_path}")

    # ----------------------------------------------------
    # Step 7: Generate diagnostic visualization charts
    # ----------------------------------------------------
    print("\n[Step 7. Diagnostic Visualizations]")
    os.makedirs('notebooks', exist_ok=True)

    # 7.1 Feature Importance Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    importance = best_model.feature_importances_
    sorted_idx = np.argsort(importance)
    colors = plt.cm.RdYlGn(importance[sorted_idx] / importance.max())
    ax.barh(range(len(sorted_idx)), importance[sorted_idx], color=colors)
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feature_cols[i] for i in sorted_idx])
    ax.set_xlabel('Feature Importance (Gain)')
    ax.set_title('XGBoost ETA Model - Feature Importance')
    plt.tight_layout()
    plt.savefig('notebooks/feature_importance.png', dpi=150)
    plt.close()
    print("   [Chart Created]: notebooks/feature_importance.png")

    # 7.2 Actual vs Predicted Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test / 60.0, y_pred / 60.0, alpha=0.3, s=10, c='#3B82F6')
    ax.plot([0, y_test.max() / 60.0], [0, y_test.max() / 60.0],
            'r--', linewidth=2, label='Perfect Prediction')
    ax.set_xlabel('Actual ETA (minutes)')
    ax.set_ylabel('Predicted ETA (minutes)')
    ax.set_title(f'XGBoost ETA Prediction (R2 = {r2:.4f})')
    ax.legend()
    plt.tight_layout()
    plt.savefig('notebooks/prediction_scatter.png', dpi=150)
    plt.close()
    print("   [Chart Created]: notebooks/prediction_scatter.png")

    # 7.3 Residual Distribution Plot
    residuals = (y_test - y_pred) / 60.0  # in minutes
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(residuals, bins=50, color='#8B5CF6', alpha=0.7, edgecolor='white')
    ax.axvline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Prediction Error (minutes)')
    ax.set_ylabel('Count')
    ax.set_title(f'Residual Distribution (Mean Error: {residuals.mean():.2f} min)')
    plt.tight_layout()
    plt.savefig('notebooks/residual_distribution.png', dpi=150)
    plt.close()
    print("   [Chart Created]: notebooks/residual_distribution.png")

    # 7.4 Hourly Prediction Error Breakdown
    test_df = X_test.copy()
    test_df['actual'] = y_test.values
    test_df['predicted'] = y_pred
    test_df['abs_error'] = np.abs(test_df['actual'] - test_df['predicted'])
    hourly_mae = test_df.groupby('hour')['abs_error'].mean() / 60.0

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(hourly_mae.index, hourly_mae.values, color='#10B981', alpha=0.8)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('MAE (minutes)')
    ax.set_title('Prediction Error by Hour of Day')
    ax.set_xticks(range(0, 24))
    plt.tight_layout()
    plt.savefig('notebooks/hourly_mae.png', dpi=150)
    plt.close()
    print("   [Chart Created]: notebooks/hourly_mae.png")

    # 7.5 Optional SHAP Tree Explainer Summary
    try:
        import shap
        explainer = shap.TreeExplainer(best_model)
        sample_size = min(500, len(X_test))
        X_sample = X_test.iloc[:sample_size]
        shap_values = explainer.shap_values(X_sample)

        fig = plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title('SHAP Feature Impact on ETA Prediction')
        plt.tight_layout()
        plt.savefig('notebooks/shap_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("   [Chart Created]: notebooks/shap_summary.png")
    except Exception as e:
        print(f"   [SHAP Skipped]: {e}")

    print("=" * 60)
    print("[SUCCESS] XGBOOST ETA MODEL TRAINING COMPLETE")
    print(f"   Model:    {model_path}")
    print(f"   Metrics:  {metrics_path}")
    print("   Charts:   notebooks/*.png")
    print("=" * 60)

    return best_model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train XGBoost ETA Prediction Model")
    parser.add_argument('--data', default='data/processed/mta_features.csv', help='Feature CSV path')
    parser.add_argument('--model', default='models/xgboost_eta_model.pkl', help='Output model path')
    parser.add_argument('--quick', action='store_true', help='Quick mode with smaller grid')
    args = parser.parse_args()

    train_xgboost_eta(data_path=args.data, model_path=args.model, quick_mode=args.quick)


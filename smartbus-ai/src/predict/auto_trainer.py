import sys
import os
import time
import json
import threading
import gc
from datetime import datetime
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.stdout.reconfigure(encoding='utf-8')

FEATURE_COLUMNS = [
    'distance_km', 'log_distance', 'distance_bucket',
    'hour', 'minute', 'day_of_week', 'is_weekend', 'is_rush_hour', 'time_period',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'proximity_code',
    'delay_seconds', 'delay_minutes', 'is_delayed', 'delay_bucket',
    'dist_x_rush', 'dist_x_period'
]

class AutoTrainer:
    def __init__(self, base_dir: str = None):
        if base_dir is None:
            # Walk up to find 'smartbus-ai'
            curr_dir = os.path.abspath(os.path.dirname(__file__))
            while curr_dir and not curr_dir.endswith('smartbus-ai'):
                parent = os.path.dirname(curr_dir)
                if parent == curr_dir:
                    break
                curr_dir = parent
            base_dir = curr_dir if curr_dir.endswith('smartbus-ai') else os.path.abspath(os.path.dirname(__file__))
        
        self.base_dir = base_dir
        self._check_interval_sec = 1800  # Check every 30 minutes
        self._min_new_samples = 50  # Minimum new samples to trigger training
        self._max_training_samples = 2000  # Sliding window cap
        self._running = False
        self._last_trained_row_count = 0  # Track how many rows were in CSV at last training
        self._training_log = []  # List of training results
        self._lock = threading.Lock()
        
        # Paths
        self.labeled_data_path = os.path.join(self.base_dir, 'data', 'realtime', 'labeled_trips.csv')
        self.model_path = os.path.join(self.base_dir, 'models', 'xgboost_eta_upsi.pkl')
        self.features_path = os.path.join(self.base_dir, 'models', 'xgboost_eta_upsi_features.pkl')
        self.base_model_path = os.path.join(self.base_dir, 'models', 'xgboost_eta_model.pkl')
        self.log_path = os.path.join(self.base_dir, 'data', 'realtime', 'training_log.json')
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(self.labeled_data_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        # Load training log if exists
        self._load_training_log()

    def _load_training_log(self):
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    self._training_log = json.load(f)
            except Exception as e:
                print(f"[AUTO-TRAINER] Error loading training log: {e}")

    def _save_training_log(self):
        try:
            with open(self.log_path, 'w', encoding='utf-8') as f:
                json.dump(self._training_log, f, indent=4)
        except Exception as e:
            print(f"[AUTO-TRAINER] Error saving training log: {e}")

    def start(self):
        if not self._running:
            self._running = True
            print(f"[AUTO-TRAINER] Starting AutoTrainer daemon. Interval: {self._check_interval_sec}s")
            self._thread = threading.Thread(target=self._check_loop, daemon=True)
            self._thread.start()

    def stop(self):
        if self._running:
            self._running = False
            print("[AUTO-TRAINER] Stopping AutoTrainer daemon.")

    def _check_loop(self):
        while self._running:
            self._check_and_train()
            # Sleep in chunks to allow stopping
            for _ in range(self._check_interval_sec):
                if not self._running:
                    break
                time.sleep(1)

    def _get_current_row_count(self) -> int:
        if not os.path.exists(self.labeled_data_path):
            return 0
        try:
            with open(self.labeled_data_path, 'rb') as f:
                # Subtract header
                return sum(1 for _ in f) - 1
        except Exception:
            return 0

    def _check_and_train(self):
        current_rows = self._get_current_row_count()
        if current_rows - self._last_trained_row_count >= self._min_new_samples:
            print(f"[AUTO-TRAINER] Threshold reached. {current_rows - self._last_trained_row_count} new samples. Triggering training.")
            self._do_training()

    def train_now(self) -> dict:
        print("[AUTO-TRAINER] Forcing immediate training...")
        return self._do_training()

    def get_status(self) -> dict:
        current_rows = self._get_current_row_count()
        last_training_time = None
        current_model_mae = None
        if self._training_log:
            last_entry = self._training_log[-1]
            last_training_time = last_entry.get('time')
            current_model_mae = last_entry.get('new_mae') if last_entry.get('status') == 'accepted' else last_entry.get('old_mae')

        return {
            'total_labeled_samples': current_rows,
            'samples_since_last_training': current_rows - self._last_trained_row_count,
            'last_training_time': last_training_time,
            'current_model_mae': current_model_mae,
            'training_history': self._training_log
        }

    def _do_training(self) -> dict:
        with self._lock:
            if not os.path.exists(self.labeled_data_path):
                print(f"[AUTO-TRAINER] Error: Labeled data file not found at {self.labeled_data_path}")
                return {'error': 'data not found'}
                
            try:
                # 1. Load labeled_trips.csv
                df = pd.read_csv(self.labeled_data_path)
                
                # 2. Take the last self._max_training_samples rows (sliding window)
                if len(df) > self._max_training_samples:
                    df = df.tail(self._max_training_samples)
                
                samples_total = len(df)
                if samples_total == 0:
                    print("[AUTO-TRAINER] No data to train on.")
                    return {'error': 'no data'}

                # 3. Extract X and y
                for col in FEATURE_COLUMNS:
                    if col not in df.columns:
                        df[col] = 0
                
                X = df[FEATURE_COLUMNS]
                
                if 'eta_seconds' not in df.columns:
                    print("[AUTO-TRAINER] Target column 'eta_seconds' missing.")
                    return {'error': 'target missing'}
                    
                y = df['eta_seconds']

                # 4. Split 80/20 for train/test
                if len(df) < 5:
                    print("[AUTO-TRAINER] Not enough data for train/test split.")
                    return {'error': 'not enough data'}
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                # 5. Load current model
                current_model = None
                old_mae = None
                old_rmse = None
                
                if os.path.exists(self.model_path):
                    current_model = joblib.load(self.model_path)
                    print(f"[AUTO-TRAINER] Loaded UPSI model from {self.model_path}")
                elif os.path.exists(self.base_model_path):
                    current_model = joblib.load(self.base_model_path)
                    print(f"[AUTO-TRAINER] Loaded base model from {self.base_model_path}")

                # 6. Evaluate current model on test set
                if current_model is not None:
                    y_pred_old = current_model.predict(X_test)
                    old_mae = float(mean_absolute_error(y_test, y_pred_old))
                    old_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_old)))
                else:
                    print("[AUTO-TRAINER] No existing model found. Training from scratch.")

                # 7. Train new model — always start from BASE model booster
                #    to prevent unbounded tree explosion from repeated incremental additions
                new_model = xgb.XGBRegressor(
                    n_estimators=50,
                    learning_rate=0.02,
                    max_depth=5,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=42
                )
                
                # Use the BASE pre-trained model booster (not the accumulated one)
                # This ensures tree count stays bounded: base_trees + 50
                xgb_model_arg = None
                base_model = None
                if os.path.exists(self.base_model_path):
                    try:
                        base_model = joblib.load(self.base_model_path)
                        xgb_model_arg = base_model.get_booster()
                        print("[AUTO-TRAINER] Using BASE model booster for training (prevents tree explosion).")
                    except Exception as e:
                        print(f"[AUTO-TRAINER] Could not load base model: {e}. Training fresh.")
                
                new_model.fit(X_train, y_train, xgb_model=xgb_model_arg)

                # 8. Evaluate new model on test set
                y_pred_new = new_model.predict(X_test)
                new_mae = float(mean_absolute_error(y_test, y_pred_new))
                new_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_new)))
                
                improvement_pct = 0.0
                status = 'rejected'
                
                # 9. Validation gate
                if old_mae is None:
                    status = 'accepted'
                    improvement_pct = 100.0
                else:
                    if new_mae <= old_mae * 1.05:
                        status = 'accepted'
                        improvement_pct = ((old_mae - new_mae) / old_mae) * 100.0
                        
                if status == 'accepted':
                    print(f"[AUTO-TRAINER] Model ACCEPTED. New MAE: {new_mae:.2f} (Old: {old_mae if old_mae else 'N/A'})")
                    # Atomic write: dump to .tmp then rename to prevent corrupted reads
                    tmp_model = self.model_path + '.tmp'
                    tmp_features = self.features_path + '.tmp'
                    joblib.dump(new_model, tmp_model)
                    joblib.dump(FEATURE_COLUMNS, tmp_features)
                    os.replace(tmp_model, self.model_path)
                    os.replace(tmp_features, self.features_path)
                    self._save_model_snapshot(new_model)
                else:
                    print(f"[AUTO-TRAINER] Model REJECTED. New MAE: {new_mae:.2f} > 1.05 * Old MAE ({old_mae:.2f})")

                # 11. Log result
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                result_dict = {
                    'time': timestamp,
                    'samples_total': samples_total,
                    'samples_used': len(X_train),
                    'old_mae': round(old_mae, 2) if old_mae is not None else None,
                    'new_mae': round(new_mae, 2),
                    'old_rmse': round(old_rmse, 2) if old_rmse is not None else None,
                    'new_rmse': round(new_rmse, 2),
                    'improvement_pct': round(improvement_pct, 2),
                    'status': status
                }
                self._training_log.append(result_dict)
                self._save_training_log()

                # 12. Update row count
                self._last_trained_row_count = self._get_current_row_count()

                # 13. Memory efficiency
                del df, X, y, X_train, X_test, y_train, y_test
                gc.collect()

                return result_dict
                
            except Exception as e:
                print(f"[AUTO-TRAINER] Training failed: {e}")
                return {'error': str(e)}

    def _save_model_snapshot(self, model):
        """Archives an accepted model into models/history/, keeping the 5 most recent snapshots."""
        try:
            history_dir = os.path.join(os.path.dirname(self.model_path), 'history')
            os.makedirs(history_dir, exist_ok=True)
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            snap_path = os.path.join(history_dir, f"xgboost_eta_upsi_{ts}.pkl")
            joblib.dump(model, snap_path)
            
            # Keep only the 5 most recent snapshots to bound disk usage
            files = sorted(
                [os.path.join(history_dir, f) for f in os.listdir(history_dir) if f.endswith('.pkl')],
                key=os.path.getmtime
            )
            while len(files) > 5:
                oldest = files.pop(0)
                try:
                    os.remove(oldest)
                except Exception:
                    pass
            print(f"[AUTO-TRAINER] Archived model snapshot: {os.path.basename(snap_path)}")
        except Exception as e:
            print(f"[AUTO-TRAINER] Snapshot backup warning: {e}")

if __name__ == '__main__':
    trainer = AutoTrainer()
    result = trainer.train_now()
    print("Training result:", json.dumps(result, indent=2))

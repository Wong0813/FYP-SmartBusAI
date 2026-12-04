"""
SmartBus UPSI — Anomaly Detection System
Phase 4B: Detects speeding, route off-track deviations, long halts, and lost signals
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, model_path: str = 'models/anomaly_detector.pkl'):
        cur = os.path.abspath(__file__)
        while os.path.basename(cur) != 'smartbus-ai' and os.path.dirname(cur) != cur:
            cur = os.path.dirname(cur)
        base_dir = cur if os.path.basename(cur) == 'smartbus-ai' else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        resolved_path = model_path if os.path.exists(model_path) else os.path.join(base_dir, model_path)
        
        self.model_path = resolved_path
        if os.path.exists(resolved_path):
            self.model = joblib.load(resolved_path)
            self.is_fitted = True
        else:
            self.model = IsolationForest(
                n_estimators=100,
                contamination=0.04,
                random_state=42
            )
            self.is_fitted = False

    def train_synthetic_baseline(self):
        """
        Train baseline model using realistic simulated campus telemetry distributions:
        Features: [speed_kmh, off_route_meters, halt_seconds, time_since_update_s]
        """
        np.random.seed(42)
        n_samples = 2000
        
        # Normal driving conditions on campus:
        # Speed: 15~35 km/h, Deviation: 0~35m, Halts: 0~90s, Telemetry delta: 1~3s
        speeds = np.random.normal(loc=25, scale=6, size=n_samples).clip(0, 45)
        deviations = np.random.exponential(scale=15, size=n_samples).clip(0, 70)
        halts = np.random.exponential(scale=30, size=n_samples).clip(0, 120)
        telemetry_deltas = np.random.uniform(1, 4, size=n_samples)
        
        X_normal = np.column_stack([speeds, deviations, halts, telemetry_deltas])
        
        self.model.fit(X_normal)
        self.is_fitted = True
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        print(f"✅ Anomaly detector baseline fitted and saved to {self.model_path}")

    def evaluate_telemetry(self, speed_kmh: float, off_route_meters: float = 0.0,
                           halt_seconds: float = 0.0, time_since_update_s: float = 2.0,
                           bus_status: str = "WORKING") -> dict:
        """
        Evaluate real-time telemetry tuple.
        Combines deterministic rules (instant safety alerts) with Isolation Forest score.
        """
        if not self.is_fitted:
            self.train_synthetic_baseline()

        features = np.array([[speed_kmh, off_route_meters, halt_seconds, time_since_update_s]])
        
        # Isolation Forest prediction: -1 = anomaly, 1 = normal
        ml_prediction = int(self.model.predict(features)[0])
        raw_anomaly_score = float(self.model.score_samples(features)[0]) # Range approx -0.8 to -0.3

        alerts = []
        severity = "NORMAL"

        # Deterministic domain rule checks:
        if speed_kmh > 45.0:
            alerts.append(f"Speeding Alert: Campus speed reached {speed_kmh:.1f} km/h (Limit: 40 km/h)!")
            severity = "HIGH"

        if off_route_meters > 80.0:
            alerts.append(f"Route Deviation: Bus deviated from scheduled path by approx {off_route_meters:.0f} meters!")
            severity = "HIGH" if off_route_meters > 150 else "MEDIUM"

        if bus_status == "WORKING" and speed_kmh < 1.0 and halt_seconds > 180.0:
            alerts.append(f"Abnormal Halt: Vehicle in WORKING status but stationary for over {int(halt_seconds / 60)} minutes!")
            severity = "MEDIUM"

        if time_since_update_s > 60.0:
            alerts.append(f"Signal Timeout: No GPS heartbeat received for {int(time_since_update_s)} seconds!")
            severity = "HIGH"

        is_anomaly = (ml_prediction == -1) or len(alerts) > 0
        
        # If only ML flagged anomaly but no rule triggered, mark as LOW severity
        if ml_prediction == -1 and severity == "NORMAL":
            severity = "LOW"

        return {
            "is_anomaly": is_anomaly,
            "severity": severity if is_anomaly else "NORMAL",
            "anomaly_score": round(raw_anomaly_score, 4),
            "alerts": alerts,
            "telemetry": {
                "speed_kmh": speed_kmh,
                "off_route_meters": off_route_meters,
                "halt_seconds": halt_seconds,
                "time_since_update_s": time_since_update_s
            }
        }

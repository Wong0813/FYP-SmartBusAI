"""
SmartBus UPSI — ETA Prediction API Endpoint
With automatic model hot-reload for self-learning pipeline.
"""

import os
import sys
import threading
from datetime import datetime
import numpy as np
import joblib
from flask import Blueprint, request, jsonify

# Ensure parent path is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.predict import WeatherService

eta_bp = Blueprint('eta_bp', __name__)
weather_svc = WeatherService()

# --- Model Hot-Reload System ---
_model_lock = threading.Lock()
_model_mtime = 0.0  # Last known modification time of model file

# Attempt model load (prioritize UPSI fine-tuned model)
upsi_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'xgboost_eta_upsi.pkl'))
base_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'xgboost_eta_model.pkl'))
model_path = upsi_model_path if os.path.exists(upsi_model_path) else base_model_path
features_path = model_path.replace('.pkl', '_features.pkl')

ml_model = None
feature_columns = []
if os.path.exists(model_path):
    try:
        ml_model = joblib.load(model_path)
        _model_mtime = os.path.getmtime(model_path)
        if os.path.exists(features_path):
            feature_columns = joblib.load(features_path)
        print(f"[ETA] Model loaded: {os.path.basename(model_path)}")
    except Exception as e:
        print(f"Error loading XGBoost model: {e}")


def _maybe_reload_model():
    """Check if model file has been updated by auto-trainer and reload if needed."""
    global ml_model, feature_columns, _model_mtime, model_path
    try:
        # Always prefer the UPSI fine-tuned model
        check_path = upsi_model_path if os.path.exists(upsi_model_path) else base_model_path
        if not os.path.exists(check_path):
            return
        current_mtime = os.path.getmtime(check_path)
        if current_mtime > _model_mtime:
            with _model_lock:
                # Double-check after acquiring lock
                current_mtime = os.path.getmtime(check_path)
                if current_mtime > _model_mtime:
                    new_model = joblib.load(check_path)
                    feat_path = check_path.replace('.pkl', '_features.pkl')
                    new_features = joblib.load(feat_path) if os.path.exists(feat_path) else feature_columns
                    # Atomic swap
                    ml_model = new_model
                    feature_columns = new_features
                    model_path = check_path
                    _model_mtime = current_mtime
                    print(f"[ETA] Hot-reloaded updated model: {os.path.basename(check_path)}")
    except Exception as e:
        print(f"[ETA] Model reload check failed (non-fatal): {e}")

@eta_bp.route('/api/predict_eta', methods=['POST'])
def predict_eta():
    """
    POST payload:
    {
        "distance_km": 1.2,
        "current_speed_kmh": 25.0,
        "route_name": "Laluan 1",
        "next_stop": "SS",
        "delay_seconds": 30.0
    }
    """
    body = request.get_json(silent=True) or {}

    # Check if auto-trainer has produced a newer model
    _maybe_reload_model()

    try:
        distance_km = float(body.get('distance_km', 1.0))
        current_speed = float(body.get('current_speed_kmh', 25.0))
        delay_sec = float(body.get('delay_seconds', 0.0))
    except (ValueError, TypeError) as e:
        return jsonify({
            "status": "error",
            "message": f"Invalid numeric input: {e}"
        }), 400

    now = datetime.now()
    hour = now.hour
    minute = now.minute
    dow = now.weekday()
    is_weekend = 1 if dow >= 5 else 0
    is_rush = 1 if hour in [7, 8, 9, 16, 17, 18] else 0

    base_eta_seconds = 0.0

    if ml_model and feature_columns:
        # time_period: must match feature_engineering.py exactly (5 buckets 0-4)
        if 6 <= hour < 10:
            time_period = 0    # Morning
        elif 10 <= hour < 14:
            time_period = 1    # Midday
        elif 14 <= hour < 17:
            time_period = 2    # Afternoon
        elif 17 <= hour < 21:
            time_period = 3    # Evening
        else:
            time_period = 4    # Night

        # distance_bucket: must match feature_engineering.py exactly (6 bins 0-5)
        if distance_km <= 0.3:
            distance_bucket = 0
        elif distance_km <= 0.8:
            distance_bucket = 1
        elif distance_km <= 1.5:
            distance_bucket = 2
        elif distance_km <= 3.0:
            distance_bucket = 3
        elif distance_km <= 10.0:
            distance_bucket = 4
        else:
            distance_bucket = 5

        # proximity_code: match realtime_collector.py (5 levels 0-4)
        if distance_km < 0.2:
            proximity_code = 0
        elif distance_km < 0.5:
            proximity_code = 1
        elif distance_km < 1.0:
            proximity_code = 2
        elif distance_km < 2.0:
            proximity_code = 3
        else:
            proximity_code = 4

        # delay_bucket: match feature_engineering.py (5 bins 0-4)
        if delay_sec <= -60:
            delay_bucket = 0   # early
        elif delay_sec <= 60:
            delay_bucket = 1   # on-time
        elif delay_sec <= 180:
            delay_bucket = 2   # slight
        elif delay_sec <= 600:
            delay_bucket = 3   # moderate
        else:
            delay_bucket = 4   # severe

        # Assemble feature dict (strictly matching training column order)
        feat_dict = {
            'distance_km': distance_km,
            'log_distance': np.log1p(distance_km),
            'distance_bucket': distance_bucket,
            'hour': hour,
            'minute': minute,
            'day_of_week': dow,
            'is_weekend': is_weekend,
            'is_rush_hour': is_rush,
            'time_period': time_period,
            'hour_sin': np.sin(2 * np.pi * hour / 24),
            'hour_cos': np.cos(2 * np.pi * hour / 24),
            'dow_sin': np.sin(2 * np.pi * dow / 7),
            'dow_cos': np.cos(2 * np.pi * dow / 7),
            'proximity_code': proximity_code,
            'delay_seconds': delay_sec,
            'delay_minutes': delay_sec / 60.0,
            'is_delayed': 1 if delay_sec > 120 else 0,
            'delay_bucket': delay_bucket,
            'dist_x_rush': distance_km * is_rush,
            'dist_x_period': distance_km * time_period
        }
        feature_vector = np.array([[feat_dict.get(c, 0.0) for c in feature_columns]])
        base_eta_seconds = float(ml_model.predict(feature_vector)[0])
    else:
        # Calibrated campus physical heuristic: (dist / speed) * 3600 + delay + stop traffic factor
        effective_speed = max(12.0, min(current_speed, 45.0))
        base_eta_seconds = (distance_km / effective_speed) * 3600.0 + delay_sec
        if is_rush:
            base_eta_seconds *= 1.15

    # Weather impact adjustment
    weather_info = weather_svc.get_weather_forecast()
    weather_multiplier = weather_info.get('delay_multiplier', 1.0)
    adjusted_eta_seconds = max(30.0, base_eta_seconds * weather_multiplier)

    eta_minutes = round(adjusted_eta_seconds / 60.0, 1)

    return jsonify({
        "status": "success",
        "distance_km": distance_km,
        "eta_seconds": round(adjusted_eta_seconds),
        "eta_minutes": eta_minutes,
        "eta_label": f"{int(round(eta_minutes))} min" if eta_minutes >= 1.0 else "< 1 min",
        "weather_adjustment": {
            "condition": weather_info.get("condition"),
            "multiplier": weather_multiplier,
            "advisory": weather_info.get("advisory")
        },
        "model_engine": "XGBoost Regressor" if ml_model else "Calibrated Campus Heuristic"
    })

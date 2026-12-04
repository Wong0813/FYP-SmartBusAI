"""
SmartBus UPSI — Predict Module
ETA Prediction, Weather Impact, Ridership Density, Anomaly Detection,
and Self-Learning Pipeline (Realtime Collector + Auto Trainer)
"""

from .weather_service import WeatherService
from .ridership_predictor import RidershipPredictor
from .anomaly_detector import AnomalyDetector

# Self-learning pipeline (lazy imports to avoid crash if Firebase not configured)
try:
    from .realtime_collector import RealtimeCollector
except ImportError:
    RealtimeCollector = None

try:
    from .auto_trainer import AutoTrainer
except ImportError:
    AutoTrainer = None

__all__ = ['WeatherService', 'RidershipPredictor', 'AnomalyDetector',
           'RealtimeCollector', 'AutoTrainer']

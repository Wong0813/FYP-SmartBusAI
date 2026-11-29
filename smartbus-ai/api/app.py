"""
SmartBus UPSI — AI Microservice Main Application
Combines XGBoost ETA, Chatbot NLP, Pathfinding, Anomaly Detection,
and Self-Learning Pipeline (Realtime Collector + Auto Trainer).
"""

from flask import Flask, jsonify
from flask_cors import CORS
import os
import sys

# Ensure root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.routes.eta_routes import eta_bp
from api.routes.chat_routes import chat_bp
from api.routes.route_recommend_routes import recommend_bp
from api.routes.anomaly_routes import anomaly_bp


app = Flask(__name__)
CORS(app) # Allow Android emulator & device cross-origin requests

# Register sub-modules
app.register_blueprint(eta_bp)
app.register_blueprint(chat_bp)
app.register_blueprint(recommend_bp)
app.register_blueprint(anomaly_bp)

@app.route('/', methods=['GET'])
def index():
    return health_check()

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "online",
        "service": "SmartBus UPSI AI Core",
        "version": "2.0.0",
        "endpoints": [
            "/api/predict_eta",
            "/api/chat",
            "/api/recommend_route",
            "/api/anomaly_check",
            "/api/training_status",
            "/api/trigger_training"
        ]
    })

import threading
import subprocess
import time
import shutil

def start_adb_auto_reverse():
    """Continuously ensures 'adb reverse tcp:5000 tcp:5000' is active whenever a phone is plugged in via USB."""
    # Skip on non-Windows (e.g. Render Linux deployment)
    if os.name != 'nt':
        return
    
    adb_candidates = [
        "adb",
        os.path.expanduser(r"~\AppData\Local\Android\Sdk\platform-tools\adb.exe"),
    ]
    adb_path = None
    for c in adb_candidates:
        if os.path.exists(c) or (c == "adb" and shutil.which("adb")):
            adb_path = c
            break

    if not adb_path:
        return

    def loop():
        while True:
            try:
                subprocess.run(
                    [adb_path, "reverse", "tcp:5000", "tcp:5000"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            except Exception:
                pass
            time.sleep(10)  # Poll every 10s instead of 3s

    t = threading.Thread(target=loop, daemon=True, name="AdbAutoReverse")
    t.start()
    print("[ADB] Auto-Reverse daemon started (auto-reconnects phone whenever USB is plugged in)")


# --- Self-Learning Pipeline Configuration ---
# PAUSED by default: strictly uses currently trained model (xgboost_eta_upsi.pkl)
# To re-enable auto-collection & background retraining in future, set ENABLE_SELF_LEARNING=true
ENABLE_SELF_LEARNING = os.environ.get("ENABLE_SELF_LEARNING", "false").lower() == "true"

_collector = None
_trainer = None
_daemons_started = False

def start_self_learning_pipeline():
    """Start the realtime data collector and auto-trainer as background daemons (if enabled)."""
    global _collector, _trainer, _daemons_started
    if _daemons_started:
        return
    _daemons_started = True

    if not ENABLE_SELF_LEARNING:
        print("[SELF-LEARN] Auto-collection and auto-training are PAUSED.")
        print("[SELF-LEARN] Running in Production Mode using existing pre-trained model: xgboost_eta_upsi.pkl")
        return
    
    try:
        from src.predict.realtime_collector import RealtimeCollector
        _collector = RealtimeCollector()
        _collector.start()
    except Exception as e:
        print(f"[SELF-LEARN] Collector init failed (non-fatal): {e}")
        _collector = None

    try:
        from src.predict.auto_trainer import AutoTrainer
        _trainer = AutoTrainer()
        _trainer.start()
    except Exception as e:
        print(f"[SELF-LEARN] Trainer init failed (non-fatal): {e}")
        _trainer = None


def _start_all_daemons():
    """Start all background daemons (idempotent, safe to call multiple times)."""
    global _daemons_started
    if _daemons_started:
        return
    start_adb_auto_reverse()
    start_self_learning_pipeline()


# Start daemons on first request (works with both Flask dev server and Gunicorn)
@app.before_request
def _ensure_daemons():
    _start_all_daemons()


@app.route('/api/training_status', methods=['GET'])
def training_status():
    """Returns the self-learning pipeline status and training history."""
    result = {
        "self_learning": "active" if ENABLE_SELF_LEARNING else "paused",
        "mode": "Using production pre-trained model (xgboost_eta_upsi.pkl)" if not ENABLE_SELF_LEARNING else "Continuous auto-learning",
        "collector": _collector.get_stats() if _collector else None,
        "trainer": _trainer.get_status() if _trainer else None
    }
    return jsonify(result)


@app.route('/api/trigger_training', methods=['POST'])
def trigger_training():
    """Manually trigger a model retraining cycle (for admin/testing)."""
    if not _trainer:
        return jsonify({"error": "Auto-trainer not initialized"}), 503
    try:
        result = _trainer.train_now()
        return jsonify({"status": "success", "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    # In dev mode, only start daemons in the reloader child process
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        _start_all_daemons()
    print(f"[SERVER] Starting SmartBus UPSI AI Server on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=True)

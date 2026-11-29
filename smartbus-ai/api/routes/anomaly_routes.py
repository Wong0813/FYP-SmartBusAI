"""
SmartBus UPSI — Telemetry Anomaly Detection API Endpoint
"""

import os
import sys
from flask import Blueprint, request, jsonify

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.predict import AnomalyDetector

anomaly_bp = Blueprint('anomaly_bp', __name__)
detector = AnomalyDetector()

@anomaly_bp.route('/api/anomaly_check', methods=['POST'])
def check_anomaly():
    """
    POST payload:
    {
        "speed_kmh": 32.0,
        "off_route_meters": 12.0,
        "halt_seconds": 15.0,
        "time_since_update_s": 2.0,
        "status": "WORKING"
    }
    """
    body = request.get_json(silent=True) or {}

    try:
        speed = float(body.get('speed_kmh', 0.0))
        off_route = float(body.get('off_route_meters', 0.0))
        halt_sec = float(body.get('halt_seconds', 0.0))
        time_delta = float(body.get('time_since_update_s', 2.0))
    except (ValueError, TypeError) as e:
        return jsonify({
            "status": "error",
            "message": f"Invalid numeric input: {e}"
        }), 400

    status = str(body.get('status', 'WORKING'))

    try:
        result = detector.evaluate_telemetry(
            speed_kmh=speed,
            off_route_meters=off_route,
            halt_seconds=halt_sec,
            time_since_update_s=time_delta,
            bus_status=status
        )
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Anomaly detection failed: {e}"
        }), 500

    return jsonify({
        "status": "success",
        "result": result
    })

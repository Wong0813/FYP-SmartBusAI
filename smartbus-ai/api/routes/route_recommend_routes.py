"""
SmartBus UPSI — Route Recommendation API Endpoint
"""

import os
import sys
from flask import Blueprint, request, jsonify

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.routing import RouteRecommender

recommend_bp = Blueprint('recommend_bp', __name__)
recommender = RouteRecommender()

@recommend_bp.route('/api/recommend_route', methods=['POST'])
def recommend_route():
    """
    POST payload:
    {
        "origin": "KAB",
        "destination": "KUO"
    }
    """
    body = request.get_json(silent=True) or {}
    origin = (body.get('origin') or '').strip()
    destination = (body.get('destination') or '').strip()
    day_type = (body.get('day_type') or '').strip()
    custom_routes = body.get('custom_routes')

    if not origin or not destination:
        return jsonify({
            "status": "error",
            "message": "Origin and Destination are both required (e.g. origin='KAB', destination='KUO')"
        }), 400

    try:
        result = recommender.recommend(origin, destination, day_type=day_type, custom_routes=custom_routes)
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Route recommendation failed: {e}"
        }), 500

    return jsonify({
        "status": "success",
        "data": result
    })

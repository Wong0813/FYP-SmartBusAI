"""
SmartBus UPSI — AI Chatbot API Endpoint
Powered by SemanticChatbotEngine (Sentence-Transformers Neural QA)
"""

import os
import sys
from flask import Blueprint, request, jsonify

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.chatbox import SemanticChatbotEngine
from src.predict import RidershipPredictor

chat_bp = Blueprint('chat_bp', __name__)
bot_engine = SemanticChatbotEngine()
crowd_predictor = RidershipPredictor()

@chat_bp.route('/api/chat', methods=['POST'])
def handle_chat():
    """
    POST payload:
    {
        "message": "When is the next bus to KHAR?",
        "current_stop": "KAB"
    }
    """
    body = request.get_json(silent=True) or {}
    message = (body.get('message') or '').strip()
    current_stop = (body.get('current_stop') or '').strip()
    custom_routes = body.get('custom_routes')
    live_buses = body.get('live_buses')
    
    if not message:
        return jsonify({
            "status": "error",
            "message": "Message cannot be empty."
        }), 400

    try:
        result = bot_engine.process(message, context={
            "current_stop": current_stop,
            "custom_routes": custom_routes,
            "live_buses": live_buses
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Chatbot processing failed: {e}",
            "intent": "error",
            "confidence": 0.0,
            "entities": {},
            "response": "Sorry, an internal error occurred. Please try again."
        }), 500

    # Optional augment: if crowd intent is triggered and stop identified
    if result.get('intent') == 'crowd_query':
        stops = result.get('entities', {}).get('stops', [])
        stop_name = stops[0] if stops else "KAB"
        try:
            crowd_data = crowd_predictor.predict_crowd(stop_name)
            result['response'] = (
                f"Ridership Analysis for [{stop_name}]:\n"
                f"• Crowd Level: {crowd_data['crowd_label']} (Index: {crowd_data['crowd_index']}/100)\n"
                f"• Advisory: {crowd_data['advice']}"
            )
        except Exception:
            pass  # Keep original response if crowd prediction fails

    return jsonify({
        "status": "success",
        "query": message,
        "intent": result.get('intent', 'faq'),
        "confidence": result.get('confidence', 0.0),
        "entities": result.get('entities', {}),
        "response": result.get('response', '')
    })

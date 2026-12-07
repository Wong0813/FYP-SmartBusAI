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

    # Optional augment: if crowd intent is triggered, use mentioned stop or user's current_stop
    if result.get('intent') == 'crowd_query':
        stops = result.get('entities', {}).get('stops', [])
        stop_name = stops[0] if stops else (current_stop.upper() if current_stop else "KAB")
        lang = result.get('language', 'en')
        try:
            crowd_data = crowd_predictor.predict_crowd(stop_name)
            idx = crowd_data['crowd_index']
            lvl = crowd_data['crowd_level']
            if lang == 'zh':
                label_zh = {'HIGH': '较拥挤', 'MEDIUM': '中等', 'LOW': '较宽松'}.get(lvl, crowd_data['crowd_label'])
                adv_zh = {
                    'HIGH': '当前候车人数较多，建议提前 8–10 分钟到站。',
                    'MEDIUM': '客流正常，通常可以顺利上车。',
                    'LOW': '乘客较少，座位充足。'
                }.get(lvl, crowd_data['advice'])
                result['response'] = f"👥 **{stop_name} 拥挤度：{label_zh}**（指数 {idx}/100）\n💡 {adv_zh}"
            elif lang == 'ms':
                label_ms = {'HIGH': 'Sesak', 'MEDIUM': 'Sederhana', 'LOW': 'Tidak Sesak'}.get(lvl, crowd_data['crowd_label'])
                adv_ms = {
                    'HIGH': 'Penumpang agak ramai — digalakkan tiba 8–10 minit awal.',
                    'MEDIUM': 'Aliran penumpang biasa dan tempat duduk masih mudah didapati.',
                    'LOW': 'Penumpang kurang — banyak tempat duduk tersedia.'
                }.get(lvl, crowd_data['advice'])
                result['response'] = f"👥 **Tahap Sesak {stop_name}: {label_ms}** ({idx}/100)\n💡 {adv_ms}"
            else:
                result['response'] = (
                    f"👥 **{stop_name} Crowd: {crowd_data['crowd_label']}** ({idx}/100)\n"
                    f"💡 {crowd_data['advice']}"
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

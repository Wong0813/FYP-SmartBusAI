"""
SmartBus UPSI — AI Core Package
Categorized into:
  - chatbox: Natural language understanding, Sentence-Transformers semantic engine & QA
  - predict: XGBoost ETA prediction, weather services, ridership, and anomaly detection
  - routing: Campus BFS pathfinding and route recommendations
"""

# Re-exports for convenient top-level access
from src.chatbox.semantic_chatbot_engine import SemanticChatbotEngine
from src.chatbox.chatbot_engine import ChatbotEngine, EntityExtractor
from src.predict.weather_service import WeatherService
from src.predict.ridership_predictor import RidershipPredictor
from src.predict.anomaly_detector import AnomalyDetector
from src.routing.route_recommender import RouteRecommender

__all__ = [
    'SemanticChatbotEngine',
    'ChatbotEngine',
    'EntityExtractor',
    'WeatherService',
    'RidershipPredictor',
    'AnomalyDetector',
    'RouteRecommender'
]

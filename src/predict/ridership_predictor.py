"""
SmartBus UPSI — Ridership & Crowding Predictor
Phase 4D: Predicts passenger crowding level by campus timetable, stop, and hour
"""

from datetime import datetime

class RidershipPredictor:
    def __init__(self):
        # Campus demand profiles across 24 hours (0.0 to 1.0)
        self.hourly_profile = {
            7: 0.70,   # Morning travel to 8am classes
            8: 0.95,   # Class start peak
            9: 0.45,   # Mid-morning study
            10: 0.40,
            11: 0.50,
            12: 0.85,  # Lunch rush
            13: 0.75,
            14: 0.50,  # Afternoon classes
            15: 0.45,
            16: 0.80,  # Class dismissal
            17: 0.90,  # Evening dorm return
            18: 0.80,  # Dinner rush
            19: 0.50,
            20: 0.35,
            21: 0.25,
            22: 0.15
        }

        # High-traffic hub multipliers
        self.stop_weights = {
            "KAB": 1.4,   # Primary Residential College
            "PSS": 1.25,  # Central Library
            "DKP": 1.2,   # Main Lecture Halls
            "SS": 1.1,    # Sports Stadium
            "PT": 1.0,
            "KA": 1.0,
            "PKR": 0.8,
            "FM": 0.8,
            "KUO": 1.15,
            "KHAR": 1.2
        }

    def predict_crowd(self, stop_code: str, hour: int = None, is_weekend: bool = None) -> dict:
        now = datetime.now()
        target_hour = hour if hour is not None else now.hour
        is_wk = is_weekend if is_weekend is not None else (now.weekday() >= 5)

        base_load = self.hourly_profile.get(target_hour, 0.20)
        if is_wk:
            base_load *= 0.45 # Weekend volume drops significantly

        stop_key = stop_code.strip().upper()
        weight = self.stop_weights.get(stop_key, 1.0)

        # Calculate estimated passenger waiting index (0 to 100)
        crowd_index = min(100, int(base_load * weight * 100))

        if crowd_index > 75:
            level = "HIGH"
            level_label = "High Crowding"
            advice = "High passenger volume expected at this stop. Consider arriving 8-10 minutes early."
        elif crowd_index > 40:
            level = "MEDIUM"
            level_label = "Moderate"
            advice = "Normal passenger flow. Seats are generally accessible."
        else:
            level = "LOW"
            level_label = "Low Crowding"
            advice = "Light passenger demand. Ample seats available with quick boarding."

        return {
            "stop": stop_key,
            "hour": target_hour,
            "is_weekend": is_wk,
            "crowd_index": crowd_index,
            "crowd_level": level,
            "crowd_label": level_label,
            "estimated_waiters": max(1, int(crowd_index * 0.35)),
            "advice": advice
        }

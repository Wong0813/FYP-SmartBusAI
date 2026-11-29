"""
SmartBus UPSI — Weather Integration & Impact Analysis
Phase 4C: Queries Tanjung Malim live weather and calculates climate delay multipliers
"""

import requests
from datetime import datetime

class WeatherService:
    # UPSI Main Campus Coordinates (Tanjung Malim, Perak, Malaysia)
    UPSI_LAT = 3.6850
    UPSI_LON = 101.5230

    def __init__(self, api_key: str = None):
        import os
        self.api_key = api_key or os.environ.get("OPENWEATHER_API_KEY", "demo_key")
        self._cache = None
        self._cache_time = None
        self._cache_ttl = 600  # Cache for 10 minutes

    def get_weather_forecast(self) -> dict:
        """
        Fetch real-time weather with 10-minute caching.
        If offline or no key, provides realistic monsoon campus simulation.
        """
        import time as _time
        now = _time.time()
        if self._cache and self._cache_time and (now - self._cache_time) < self._cache_ttl:
            return self._cache
        if self.api_key and self.api_key != "demo_key":
            try:
                url = "https://api.openweathermap.org/data/2.5/weather"
                params = {
                    "lat": self.UPSI_LAT,
                    "lon": self.UPSI_LON,
                    "appid": self.api_key,
                    "units": "metric"
                }
                resp = requests.get(url, params=params, timeout=3)
                if resp.status_code == 200:
                    data = resp.json()
                    main_cond = data['weather'][0]['main']
                    desc = data['weather'][0]['description']
                    temp = data['main']['temp']
                    humidity = data['main']['humidity']
                    
                    multiplier, advice = self._calc_multiplier(main_cond, desc)
                    result = {
                        "condition": main_cond,
                        "description": desc,
                        "temp_c": round(temp, 1),
                        "humidity_pct": humidity,
                        "delay_multiplier": multiplier,
                        "advisory": advice,
                        "source": "live_api"
                    }
                    self._cache = result
                    self._cache_time = now
                    return result
            except Exception as e:
                pass

        # Simulated fallback for Malaysia Tanjung Malim tropical climate
        current_dt = datetime.now()
        # Typical tropical afternoon rain between 14:00 and 17:00
        is_afternoon_rain = (14 <= current_dt.hour <= 17)
        condition = "Rain" if is_afternoon_rain else "Clear"
        desc = "heavy tropical shower" if is_afternoon_rain else "partly cloudy"
        multiplier, advice = self._calc_multiplier(condition, desc)

        result = {
            "condition": condition,
            "description": desc,
            "temp_c": 28.5 if is_afternoon_rain else 32.0,
            "humidity_pct": 90 if is_afternoon_rain else 75,
            "delay_multiplier": multiplier,
            "advisory": advice,
            "source": "campus_tropical_simulation"
        }
        self._cache = result
        self._cache_time = now
        return result

    def _calc_multiplier(self, condition: str, description: str) -> tuple:
        cond_lower = condition.lower()
        desc_lower = description.lower()

        if "thunderstorm" in cond_lower or "heavy" in desc_lower:
            return 1.40, "Tropical thunderstorm in Tanjung Malim. Wet roads and reduced visibility may cause 30%-40% bus delays. Please wait under shelter."
        elif "rain" in cond_lower or "drizzle" in cond_lower:
            return 1.20, "Rainy conditions. Campus road traffic slowed down, expect 15%-20% trip time increase."
        elif "cloud" in cond_lower:
            return 1.05, "Partly cloudy with mild breeze. Campus transit operating normally."
        else:
            return 1.00, "Clear sunny weather. Traffic flowing smoothly with good on-time performance."

    def adjust_eta(self, base_eta_seconds: float) -> float:
        weather = self.get_weather_forecast()
        return base_eta_seconds * weather["delay_multiplier"]

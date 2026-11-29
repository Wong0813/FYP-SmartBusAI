import sys
sys.stdout.reconfigure(encoding='utf-8')

import math
import os
import csv
import threading
from datetime import datetime
import numpy as np

STOPS_COORD = {
    'KAB':   (3.7219520, 101.5187661),
    'PT':    (3.6851249, 101.5274222),
    'SS':    (3.7280498, 101.5306788),
    'KA':    (3.7242050, 101.5331618),
    'DKP':   (3.7215773, 101.5265897),
    'DTC':   (3.7250417, 101.5304421),
    'KHAR':  (3.722046,  101.521793),
    'KUO':   (3.7190178, 101.5218536),
    'TB':    (3.673572,  101.532282),
    'PC':    (3.7468128, 101.5349629),
    'PKR':   (3.6880, 101.5220),
    'FM':    (3.6890, 101.5210),
    'KK':    (3.6905, 101.5200),
    'PSS':   (3.6870, 101.5265),
}

def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

class RealtimeCollector:
    def __init__(self, base_dir: str = None):
        if base_dir is None:
            current_dir = os.path.abspath(os.path.dirname(__file__))
            while current_dir != os.path.dirname(current_dir):
                if os.path.basename(current_dir) == 'smartbus-ai':
                    base_dir = current_dir
                    break
                current_dir = os.path.dirname(current_dir)
            if base_dir is None:
                base_dir = os.path.abspath(os.path.dirname(__file__))
        
        self.base_dir = base_dir
        self.data_dir = os.path.join(self.base_dir, 'data', 'realtime')
        os.makedirs(self.data_dir, exist_ok=True)
        self.csv_path = os.path.join(self.data_dir, 'labeled_trips.csv')

        self._trip_buffers = {}
        self._last_arrival = {}
        self._lock = threading.Lock()
        self._running = False
        self._stats = {'total_pings': 0, 'total_arrivals': 0, 'total_labeled_rows': 0}
        self._listener = None

    def start(self):
        print("[COLLECTOR] Starting Realtime Collector...")
        try:
            import firebase_admin
            from firebase_admin import credentials, db
        except ImportError:
            print("[COLLECTOR] Warning: firebase_admin not installed. Cannot start collector.")
            return

        # Check for service account key
        key_path = os.path.join(self.base_dir, 'serviceAccountKey.json')
        if not os.path.exists(key_path):
            print(f"[COLLECTOR] Warning: {key_path} not found. Cannot connect to Firebase.")
            return

        if not firebase_admin._apps:
            try:
                cred = credentials.Certificate(key_path)
                firebase_admin.initialize_app(cred, {
                    'databaseURL': 'https://bus-tracking-app-30029-default-rtdb.asia-southeast1.firebasedatabase.app'
                })
            except Exception as e:
                print(f"[COLLECTOR] Firebase init error: {e}")
                return

        self._running = True
        try:
            self._listener = db.reference('/liveBuses').listen(self._on_bus_update)
            print("[COLLECTOR] Listening to Firebase RTDB updates...")
        except Exception as e:
            print(f"[COLLECTOR] Firebase listener error: {e}")

    def stop(self):
        if self._listener:
            self._listener.close()
        self._running = False
        print("[COLLECTOR] Stopped Realtime Collector.")

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def _on_bus_update(self, event):
        path = event.path
        data = event.data

        if not data or not isinstance(data, dict):
            return

        if path == '/':
            for bus_id, bus_data in data.items():
                if isinstance(bus_data, dict):
                    self._process_ping(bus_id, bus_data)
        else:
            bus_id = path.split('/')[1]
            if isinstance(data, dict) and 'latitude' in data:
                self._process_ping(bus_id, data)

    def _process_ping(self, bus_id: str, data: dict):
        status = data.get('status', 'RESTING')
        if status != 'WORKING':
            return

        lat = data.get('latitude')
        lon = data.get('longitude')
        speed = data.get('speed', 0.0)
        next_stop = data.get('nextStop')
        distance_to_next = data.get('distanceToNext', 999.0)
        route_name = data.get('routeName', 'Unknown')
        
        if lat is None or lon is None or not next_stop:
            return
            
        try:
            lat = float(lat)
            lon = float(lon)
            speed = float(speed)
            distance_to_next = float(distance_to_next)
        except (ValueError, TypeError):
            return

        # 1. Geofence sanity check: UPSI Tanjung Malim campus region
        # Discards GPS loss-of-lock (0.0, 0.0) or wild multi-kilometer drifts
        if not (3.6500 <= lat <= 3.7300 and 101.4800 <= lon <= 101.5600):
            return

        # 2. Speed sanitization: clamp between 0 and 70 km/h
        speed = max(0.0, min(speed, 70.0))

        timestamp = datetime.now()

        with self._lock:
            self._stats['total_pings'] += 1

            if bus_id not in self._trip_buffers:
                self._trip_buffers[bus_id] = []
                
            # If next stop changed, clear old buffer
            if self._trip_buffers[bus_id]:
                if self._trip_buffers[bus_id][-1]['next_stop'] != next_stop:
                    self._trip_buffers[bus_id] = []

            # 3. GPS jump filter: discard pings implying >80 km/h movement inside campus
            if self._trip_buffers[bus_id]:
                last_p = self._trip_buffers[bus_id][-1]
                dt = max(0.2, (timestamp - last_p['timestamp']).total_seconds())
                jump_dist = _haversine_km(last_p['latitude'], last_p['longitude'], lat, lon)
                implied_speed = (jump_dist / dt) * 3600.0
                if implied_speed > 80.0:
                    return  # Discard impossible GPS jump

            ping = {
                'timestamp': timestamp,
                'latitude': lat,
                'longitude': lon,
                'speed_kmh': speed,
                'route_name': route_name,
                'next_stop': next_stop,
                'distance_to_next_km': distance_to_next,
                'delay_seconds': 0.0
            }
            self._trip_buffers[bus_id].append(ping)
            
            # Cap buffer size to prevent memory leak (500 pings ~ 16 min of 2s GPS)
            MAX_BUFFER_SIZE = 500
            if len(self._trip_buffers[bus_id]) > MAX_BUFFER_SIZE:
                self._trip_buffers[bus_id] = self._trip_buffers[bus_id][-MAX_BUFFER_SIZE:]

            # Arrival logic
            if distance_to_next < 0.03 and speed < 5.0:
                arrival_key = f"{bus_id}:{next_stop}"
                last_arr_time = self._last_arrival.get(arrival_key)
                
                if last_arr_time is None or (timestamp.timestamp() - last_arr_time) > 60:
                    self._last_arrival[arrival_key] = timestamp.timestamp()
                    self._on_arrival(bus_id, next_stop, timestamp)

    def _on_arrival(self, bus_id: str, stop_name: str, arrival_time: datetime):
        self._stats['total_arrivals'] += 1
        print(f"[COLLECTOR] Bus {bus_id} arrived at {stop_name}")
        
        buffer = self._trip_buffers.get(bus_id, [])
        if not buffer:
            return

        rows = []
        for ping in buffer:
            actual_eta_seconds = (arrival_time - ping['timestamp']).total_seconds()
            if 10 <= actual_eta_seconds <= 1800:
                features = self._extract_features(ping, actual_eta_seconds)
                features['bus_id'] = bus_id
                features['route_name'] = ping['route_name']
                features['next_stop'] = ping['next_stop']
                features['collected_at'] = ping['timestamp'].isoformat()
                rows.append(features)

        if rows:
            self._stats['total_labeled_rows'] += len(rows)
            self._append_to_csv(rows)
        
        self._trip_buffers[bus_id] = []

    def _extract_features(self, ping: dict, actual_eta: float) -> dict:
        dist = ping['distance_to_next_km']
        log_dist = np.log1p(dist)
        
        # distance_bucket
        dist_bins = [-0.001, 0.3, 0.8, 1.5, 3.0, 10.0, float('inf')]
        dist_bucket = int(np.digitize(dist, dist_bins) - 1)
        
        hour = ping['timestamp'].hour
        minute = ping['timestamp'].minute
        dow = ping['timestamp'].weekday()
        
        is_weekend = 1 if dow >= 5 else 0
        is_rush_hour = 1 if hour in [7, 8, 9, 16, 17, 18] else 0
        
        if 6 <= hour < 10: time_period = 0
        elif 10 <= hour < 14: time_period = 1
        elif 14 <= hour < 17: time_period = 2
        elif 17 <= hour < 21: time_period = 3
        else: time_period = 4

        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)
        dow_sin = math.sin(2 * math.pi * dow / 7)
        dow_cos = math.cos(2 * math.pi * dow / 7)
        
        if dist < 0.2: prox = 0
        elif dist < 0.5: prox = 1
        elif dist < 1.0: prox = 2
        elif dist < 2.0: prox = 3
        else: prox = 4
        
        delay_sec = ping['delay_seconds']
        delay_min = delay_sec / 60.0
        is_delayed = 1 if delay_sec > 120 else 0
        
        delay_bins = [-float('inf'), -60, 60, 180, 600, float('inf')]
        delay_bucket = int(np.digitize(delay_sec, delay_bins) - 1)
        
        dist_x_rush = dist * is_rush_hour
        dist_x_period = dist * time_period

        return {
            'distance_km': dist,
            'log_distance': log_dist,
            'distance_bucket': dist_bucket,
            'hour': hour,
            'minute': minute,
            'day_of_week': dow,
            'is_weekend': is_weekend,
            'is_rush_hour': is_rush_hour,
            'time_period': time_period,
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
            'dow_sin': dow_sin,
            'dow_cos': dow_cos,
            'proximity_code': prox,
            'delay_seconds': delay_sec,
            'delay_minutes': delay_min,
            'is_delayed': is_delayed,
            'delay_bucket': delay_bucket,
            'dist_x_rush': dist_x_rush,
            'dist_x_period': dist_x_period,
            'eta_seconds': actual_eta
        }

    def _append_to_csv(self, rows: list):
        if not rows:
            return
            
        fieldnames = [
            'distance_km', 'log_distance', 'distance_bucket',
            'hour', 'minute', 'day_of_week', 'is_weekend', 'is_rush_hour', 'time_period',
            'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'proximity_code',
            'delay_seconds', 'delay_minutes', 'is_delayed', 'delay_bucket',
            'dist_x_rush', 'dist_x_period',
            'eta_seconds',
            'bus_id', 'route_name', 'next_stop', 'collected_at'
        ]
        
        file_exists = os.path.exists(self.csv_path)
        try:
            with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerows(rows)
        except Exception as e:
            print(f"[COLLECTOR] Error appending to CSV: {e}")

if __name__ == '__main__':
    collector = RealtimeCollector()
    collector.start()
    try:
        import time
        while True:
            time.sleep(10)
            print(f"[COLLECTOR] Stats: {collector.get_stats()}")
    except KeyboardInterrupt:
        collector.stop()

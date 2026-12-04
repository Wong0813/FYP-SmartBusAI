"""
SmartBus UPSI — Campus GPS Real-time Telemetry Collector
Phase 1, Step 1.3: Harvests real-time hardware GPS points from Firebase RTDB
for local domain adaptation & fine-tuning.
"""

import time
import os
import sys
import csv
from datetime import datetime

# Ensure stdout handles utf-8 on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def collect_from_firebase(database_url: str = None, cred_path: str = None,
                          output_csv: str = "data/processed/upsi_local_data.csv",
                          interval_sec: int = 10, total_samples: int = 50):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = [
        "timestamp", "bus_id", "route_name", "latitude", "longitude",
        "speed_kmh", "bearing", "next_stop", "distance_to_next_km", "status"
    ]

    file_exists = os.path.exists(output_csv)
    with open(output_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        print("=" * 60)
        print(f"[COLLECTOR] SMARTBUS TELEMETRY COLLECTOR STARTING ({output_csv})")
        print("=" * 60)

        # If firebase credentials available
        if cred_path and os.path.exists(cred_path):
            import firebase_admin
            from firebase_admin import credentials, db
            if not firebase_admin._apps:
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred, {'databaseURL': database_url})

            print("Connected to Firebase Realtime Database. Listening for buses...")
            ref = db.reference('/liveBuses')

            collected = 0
            while collected < total_samples:
                snapshot = ref.get()
                if snapshot and isinstance(snapshot, dict):
                    now_str = datetime.now().isoformat()
                    for bus_id, data in snapshot.items():
                        if isinstance(data, dict):
                            row = {
                                "timestamp": now_str,
                                "bus_id": bus_id,
                                "route_name": data.get("routeName", "Laluan 1"),
                                "latitude": data.get("latitude", 3.6850),
                                "longitude": data.get("longitude", 101.5230),
                                "speed_kmh": data.get("speed", 0.0),
                                "bearing": data.get("bearing", 0.0),
                                "next_stop": data.get("nextStop", "SS"),
                                "distance_to_next_km": data.get("distanceToNext", 0.8),
                                "status": data.get("status", "WORKING")
                            }
                            writer.writerow(row)
                            f.flush()
                            collected += 1
                            print(f"[{collected}/{total_samples}] Collected GPS point: {bus_id} @ {row['speed_kmh']} km/h")
                time.sleep(interval_sec)
        else:
            print("ℹ️ Note: No Firebase Admin JSON key supplied yet. Recording local campus baseline simulation...")
            # Generate simulated UPSI route telemetry for local pipeline readiness
            stops = ["KAB", "PT", "SS", "KA", "DKP"]
            for i in range(total_samples):
                now_str = datetime.now().isoformat()
                row = {
                    "timestamp": now_str,
                    "bus_id": "BUS_01",
                    "route_name": "Laluan 1",
                    "latitude": round(3.6850 + (i * 0.0003), 6),
                    "longitude": round(101.5230 + (i * 0.0002), 6),
                    "speed_kmh": round(20.0 + (i % 7) * 2.1, 1),
                    "bearing": 45.0,
                    "next_stop": stops[i % len(stops)],
                    "distance_to_next_km": round(max(0.1, 1.2 - (i % 5) * 0.25), 2),
                    "status": "WORKING"
                }
                writer.writerow(row)
                f.flush()
            print(f"✅ Generated {total_samples} sample telemetry records for training pipeline.")

if __name__ == '__main__':
    collect_from_firebase(total_samples=30)

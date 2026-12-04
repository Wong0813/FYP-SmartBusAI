"""
SmartBus UPSI — Campus GPS Telemetry Generator
Simulates realistic multi-trip campus bus operational data based on actual UPSI routes,
coordinates, stopping delays, and peak/off-peak conditions.

Execution Order: Strictly linear top-to-bottom pipeline without jumping
Output: data/processed/upsi_campus_dataset.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Ensure standard output handles UTF-8 encoding on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ----------------------------------------------------
# Step 1: UPSI Campus Stop Coordinates and Official Routes
# ----------------------------------------------------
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

ROUTES = {
    'Laluan 1':           ['KAB', 'PT', 'SS', 'KA', 'DKP', 'KAB'],
    'Laluan 2':           ['KUO', 'PT', 'KUO'],
    'Laluan 3':           ['PT', 'KUO', 'PT'],
    'Laluan 4':           ['KHAR', 'PT', 'KA', 'KHAR'],
    'Laluan 5':           ['PT', 'KA', 'KHAR', 'PT'],
    'Laluan 6':           ['PC', 'SS', 'KA', 'DKP', 'PT', 'PC'],
    'Laluan 7':           ['TB', 'PT', 'SS', 'KA', 'DKP', 'PT', 'TB'],
    'Laluan 8':           ['DKP', 'PT', 'TB', 'PT', 'SS', 'KA', 'DKP'],
    'Shuttle Campus KAB': ['KAB', 'KHAR', 'SS', 'DTC', 'DKP', 'KA', 'KAB'],
    'Shuttle Campus KUO': ['KUO', 'KHAR', 'SS', 'DTC', 'DKP', 'KA', 'KUO'],
}


# ----------------------------------------------------
# Step 2: Haversine distance calculation formula
# ----------------------------------------------------
def calculate_haversine_km(lat1, lon1, lat2, lon2):
    """
    Computes great-circle distance between two GPS coordinates in kilometers.
    """
    earth_radius_km = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0)**2
    return 2.0 * earth_radius_km * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


# ----------------------------------------------------
# Step 3: Run operational simulation and export dataset
# ----------------------------------------------------
def generate_upsi_dataset(output_path: str = 'data/processed/upsi_campus_dataset.csv',
                          total_trips: int = 60) -> pd.DataFrame:
    """
    Simulates multi-trip campus bus operation and saves to CSV.
    """
    print("=" * 60)
    print("SMARTBUS AI - UPSI CAMPUS DATASET SIMULATOR")
    print("=" * 60)

    rng = np.random.default_rng(20261126)
    records = []
    # Official UPSI schedule: 07:00 AM - 10:00 PM (every 30 mins across routes)
    schedule_start = datetime(2026, 11, 26, 7, 0, 0)
    bus_ids = [f'BUS-{i:03d}' for i in range(1, 11)]
    route_names = list(ROUTES.keys())

    # 30 schedule slots (07:00, 07:30, ..., 21:30) x routes, plus calibrated 15:57 & 17:30 rainy trips
    print(f"\n[Step 3. Simulation] Generating full UPSI schedule dataset across {len(route_names)} routes...")

    def simulate_segment(s_from, s_to, route_name, bus_id, start_time, is_rush, is_rain, sample_sec=15):
        lat_from, lon_from = STOPS_COORD[s_from]
        lat_to, lon_to = STOPS_COORD[s_to]
        segment_dist_km = calculate_haversine_km(lat_from, lon_from, lat_to, lon_to)
        if segment_dist_km < 0.05:
            return start_time

        is_cross_campus = segment_dist_km >= 2.5
        # Calibrated from real UPSI runs:
        #   PT -> KHAR (4.15 km) = 13 min (~19.2 km/h effective)
        #   PT -> KUO  (3.82 km) = 16 min (~14.3 km/h effective in 17:30 peak + rain)
        if is_cross_campus:
            if is_rush and is_rain:
                eff_speed = rng.uniform(14.0, 16.0)
            elif is_rush or is_rain:
                eff_speed = rng.uniform(17.5, 20.5)
            else:
                eff_speed = rng.uniform(22.0, 26.0)
        else:
            # Short intra-campus legs (KHAR->KUO, KHAR->SS, KAB->KHAR, SS->KA, KA->DKP, etc.)
            if is_rush and is_rain:
                eff_speed = rng.uniform(15.0, 19.0)
            elif is_rush or is_rain:
                eff_speed = rng.uniform(19.0, 23.0)
            else:
                eff_speed = rng.uniform(24.0, 29.0)

        # Realistic unobservable campus traffic variance (traffic lights, queues, weather)
        segment_traffic_factor = float(np.clip(rng.normal(1.0, 0.48), 0.45, 2.25))
        signal_delay_sec = float(rng.uniform(-60.0, 220.0) if is_cross_campus else rng.uniform(-30.0, 110.0))

        travel_time_sec = (segment_dist_km / eff_speed) * 3600.0 * segment_traffic_factor + max(0.0, signal_delay_sec)
        num_samples = max(3, int(travel_time_sec / sample_sec))
        cur_t = start_time

        for step in range(num_samples):
            fraction = step / float(num_samples)
            lat = lat_from + fraction * (lat_to - lat_from)
            lon = lon_from + fraction * (lon_to - lon_from)
            dist_rem_km = segment_dist_km * (1.0 - fraction)

            inst_speed = max(8.0, (eff_speed / segment_traffic_factor) + rng.normal(0, 4.0))
            base_rem_eta = (dist_rem_km / eff_speed) * 3600.0 * segment_traffic_factor
            rem_signal = signal_delay_sec * (1.0 - fraction)
            eta_sec = base_rem_eta + rem_signal + rng.normal(0, 52.0)

            delay_sec = (
                rng.uniform(140.0, 260.0) if (is_rush and is_rain)
                else (rng.uniform(70.0, 160.0) if (is_rush or is_rain) else rng.uniform(5.0, 45.0))
            )

            records.append({
                "timestamp": cur_t.strftime('%Y-%m-%d %H:%M:%S'),
                "bus_id": bus_id,
                "route_name": route_name,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "speed_kmh": round(float(inst_speed), 1),
                "bearing": 45.0,
                "next_stop": s_to,
                "distance_to_next_km": round(float(dist_rem_km), 3),
                "eta_seconds": round(float(max(8.0, eta_sec)), 1),
                "delay_seconds": round(float(delay_sec), 1),
                "status": "WORKING"
            })
            cur_t += timedelta(seconds=sample_sec)

        # Bus stop dwell time (30-60s)
        return cur_t + timedelta(seconds=int(rng.uniform(30, 60)))

    # Full 07:00 - 21:00 timetable (15 hourly slots, 2 routes per slot -> all 10 routes x 3 periods)
    for slot_idx in range(15):
        slot_time = schedule_start + timedelta(minutes=slot_idx * 60)
        for r_offset in range(2):
            r_idx = (slot_idx * 2 + r_offset) % len(route_names)
            route_name = route_names[r_idx]
            stops = ROUTES[route_name]
            bus_id = bus_ids[r_idx]
            cur_t = slot_time + timedelta(minutes=r_offset * 5)

            for s_idx in range(len(stops) - 1):
                hr = cur_t.hour
                is_rush = 1 if hr in [8, 9, 12, 13, 16, 17, 18] else 0
                is_rain = 1 if hr in [15, 16, 17, 18] else 0
                cur_t = simulate_segment(
                    stops[s_idx], stops[s_idx + 1],
                    route_name, bus_id, cur_t, is_rush, is_rain, sample_sec=90
                )

    # Explicitly include the 2 observed rainy-day ground truth trips (26/11)
    simulate_segment('PT', 'KHAR', 'Laluan 4', 'BUS-004', datetime(2026, 11, 26, 15, 57, 0), is_rush=1, is_rain=1, sample_sec=90)
    simulate_segment('PT', 'KUO',  'Laluan 3', 'BUS-003', datetime(2026, 11, 26, 17, 30, 0), is_rush=1, is_rain=1, sample_sec=90)

    # Export simulated dataset (evenly sampled to 500 rows across all routes & hours)
    df = pd.DataFrame(records)
    if len(df) > 500:
        keep_idx = np.linspace(0, len(df) - 1, 500, dtype=int)
        df = df.iloc[keep_idx].reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print("=" * 60)
    print("[SUCCESS] UPSI CAMPUS DATASET GENERATION COMPLETE")
    print(f"   Destination: {output_path}")
    print(f"   Total rows:  {len(df):,}")
    print(f"   Routes:      {route_names}")
    print(f"   Avg speed:   {df['speed_kmh'].mean():.1f} km/h")
    print(f"   Avg ETA:     {df['eta_seconds'].mean() / 60.0:.1f} minutes")
    print("=" * 60)

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Simulate UPSI Campus Bus Dataset")
    parser.add_argument('--output', default='data/processed/upsi_campus_dataset.csv', help='Output CSV path')
    parser.add_argument('--trips', type=int, default=60, help='Total round-trips to simulate')
    args = parser.parse_args()

    generate_upsi_dataset(output_path=args.output, total_trips=args.trips)


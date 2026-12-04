"""
SmartBus UPSI — Smart Route Recommender
Phase 4A: Multi-modal and transfer route pathfinding on UPSI Campus Transit Graph
Synced 100% with Official UPSI JHEPA BHEP Bus Routes & Real GPS Coordinates (RouteData.kt).
Supports Weekday (Laluan 1-8 + Shuttle Campus), Saturday (Laluan 9-18), Sunday (No Service),
and optional dynamic custom_routes from Firestore.
"""

from collections import defaultdict
import datetime
import math


class RouteRecommender:
    # Official UPSI Bus Stops with real campus GPS coordinates (synced with RouteData.kt)
    STOP_COORDS = {
        'KAB':  (3.7219520, 101.5187661),
        'KHAR': (3.722046,  101.521793),
        'KUO':  (3.7190178, 101.5218536),
        'SS':   (3.7280498, 101.5306788),
        'KA':   (3.7242050, 101.5331618),
        'DKP':  (3.7215773, 101.5265897),
        'DTC':  (3.7250417, 101.5304421),
        'PT':   (3.6851249, 101.5274222),
        'TB':   (3.673572,  101.532282),
        'PC':   (3.7468128, 101.5349629),
    }

    STOP_NAMES = {
        'KAB':  'Kolej Aminuddin Baki',
        'KHAR': 'Kolej Harun Aminurrashid',
        'KUO':  'Kolej Ungku Omar',
        'SS':   'Scholar Suites',
        'KA':   'Kompleks Akademik',
        'DKP':  'Dewan Kuliah Pusat',
        'DTC':  'Dewan Tuanku Canselor',
        'PT':   'Pintu Timur',
        'TB':   'Taman Bahtera',
        'PC':   'Proton City',
    }

    # Monday - Friday (synced with RouteData.weekdayRoutes)
    WEEKDAY_ROUTES = {
        'Laluan 1':           ['KAB', 'PT', 'SS', 'KA', 'DKP', 'KAB'],
        'Laluan 2':           ['KUO', 'PT', 'KUO'],
        'Laluan 3':           ['PT', 'KUO', 'PT'],
        'Laluan 4':           ['KHAR', 'PT', 'KA', 'KHAR'],
        'Laluan 5':           ['PT', 'KA', 'KHAR', 'PT'],
        'Laluan 6':           ['PC', 'SS', 'KA', 'DKP', 'PT', 'PC'],
        'Laluan 7':           ['TB', 'PT', 'SS', 'KA', 'DKP', 'PT', 'TB'],
        'Laluan 8':           ['DKP', 'PT', 'TB', 'PT', 'SS', 'KA', 'DKP'],
        'Shuttle Campus KAB': ['KAB', 'KHAR', 'SS', 'DKP', 'KA', 'KAB'],
        'Shuttle Campus KUO': ['KUO', 'KHAR', 'SS', 'DKP', 'KA', 'KUO'],
    }

    # Saturday (synced with RouteData.saturdayRoutes)
    SATURDAY_ROUTES = {
        'Laluan 9':  ['KAB', 'PT', 'KAB'],
        'Laluan 10': ['PT', 'KAB', 'PT'],
        'Laluan 11': ['KUO', 'PT', 'KUO'],
        'Laluan 12': ['PT', 'KUO', 'PT'],
        'Laluan 13': ['KHAR', 'PT', 'KHAR'],
        'Laluan 14': ['PT', 'KHAR', 'PT'],
        'Laluan 15': ['KUO', 'KAB', 'KHAR', 'SS', 'KA', 'DKP', 'KUO'],
        'Laluan 16': ['PC', 'SS', 'KA', 'DKP', 'PT', 'PC'],
        'Laluan 17': ['TB', 'PT', 'SS', 'KA', 'DKP', 'PT', 'TB'],
        'Laluan 18': ['DKP', 'PT', 'TB', 'PT', 'SS', 'KA', 'DKP'],
    }

    def __init__(self):
        self.routes = {**self.WEEKDAY_ROUTES, **self.SATURDAY_ROUTES}
        self.AVG_BUS_SPEED_KMH = 26.0
        self.WALK_SPEED_KMH = 4.5
        self.DWELL_MIN_PER_STOP = 0.8

    @staticmethod
    def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r = 6371.0
        d_lat = math.radians(lat2 - lat1)
        d_lon = math.radians(lon2 - lon1)
        a = (math.sin(d_lat / 2) ** 2 +
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
             math.sin(d_lon / 2) ** 2)
        return r * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))

    def _segment_distance_km(self, path_stops: list) -> float:
        if len(path_stops) < 2:
            return 0.0
        total = 0.0
        for i in range(len(path_stops) - 1):
            c1 = self.STOP_COORDS.get(path_stops[i])
            c2 = self.STOP_COORDS.get(path_stops[i + 1])
            if c1 and c2:
                # 1.25x road tortuosity factor over straight-line distance
                total += self._haversine_km(c1[0], c1[1], c2[0], c2[1]) * 1.25
            else:
                total += 1.0
        return total

    def _estimate_walking_minutes(self, origin: str, destination: str) -> int:
        if origin == destination:
            return 0
        c1 = self.STOP_COORDS.get(origin)
        c2 = self.STOP_COORDS.get(destination)
        if c1 and c2:
            # Road/walkway distance ~1.25x straight line at 4.5 km/h
            dist_km = self._haversine_km(c1[0], c1[1], c2[0], c2[1]) * 1.25
            return max(2, int(round((dist_km / self.WALK_SPEED_KMH) * 60.0)))
        return 15

    @staticmethod
    def _extract_forward_path(stops: list, o_idx: int, d_idx: int) -> list:
        is_circular = len(stops) >= 2 and stops[0] == stops[-1]
        if d_idx > o_idx:
            return stops[o_idx:d_idx + 1]
        elif is_circular and d_idx < o_idx:
            # Wrap around circular route (avoiding duplicate junction stop)
            return stops[o_idx:-1] + stops[:d_idx + 1]
        return []

    def _resolve_active_routes(self, day_type: str = None, custom_routes: dict = None):
        if not day_type or day_type.lower() not in ['weekday', 'saturday', 'weekend', 'sunday']:
            dow = datetime.datetime.now().weekday()
            if dow == 6:
                resolved_day = 'sunday'
            elif dow == 5:
                resolved_day = 'saturday'
            else:
                resolved_day = 'weekday'
        else:
            d = day_type.lower()
            resolved_day = 'saturday' if d == 'weekend' else d

        if custom_routes and isinstance(custom_routes, dict) and len(custom_routes) > 0:
            active_routes = {k: [s.strip().upper() for s in v] for k, v in custom_routes.items() if v}
        elif resolved_day == 'sunday':
            active_routes = {}
        elif resolved_day == 'saturday':
            active_routes = self.SATURDAY_ROUTES
        else:
            active_routes = self.WEEKDAY_ROUTES

        return resolved_day, active_routes

    def get_routes_for_stop(self, stop_abbr: str, day_type: str = None, custom_routes: dict = None) -> dict:
        stop_abbr = stop_abbr.strip().upper()
        resolved_day, active_routes = self._resolve_active_routes(day_type, custom_routes)
        matching = {name: stops for name, stops in active_routes.items() if stop_abbr in stops}
        return {
            'stop': stop_abbr,
            'stop_name': self.STOP_NAMES.get(stop_abbr, stop_abbr),
            'day_type': resolved_day,
            'routes': matching
        }

    def get_route_info(self, route_query: str, custom_routes: dict = None) -> dict:
        q = route_query.strip().lower()
        pool = custom_routes if custom_routes else self.routes
        for name, stops in pool.items():
            if name.lower() == q or q in name.lower():
                schedule = 'SATURDAY' if name in self.SATURDAY_ROUTES else 'WEEKDAY'
                return {'route': name, 'stops': stops, 'schedule': schedule}
        return {}

    def recommend(self, origin: str, destination: str, day_type: str = None, custom_routes: dict = None) -> dict:
        origin = origin.strip().upper()
        destination = destination.strip().upper()

        resolved_day_type, active_routes = self._resolve_active_routes(day_type, custom_routes)
        headway_minutes = 0 if resolved_day_type == "sunday" else (30 if resolved_day_type == "weekday" else 60)
        transfer_wait_minutes = headway_minutes // 2
        walking_total = self._estimate_walking_minutes(origin, destination)

        if origin == destination:
            return {
                "origin": origin,
                "destination": destination,
                "day_type": resolved_day_type,
                "headway_minutes": headway_minutes,
                "walking_total_minutes": 0,
                "total_options": 0,
                "message": "Origin and destination are the same. Walking is immediate.",
                "solutions": []
            }

        if resolved_day_type == "sunday" or not active_routes:
            return {
                "origin": origin,
                "destination": destination,
                "day_type": resolved_day_type,
                "headway_minutes": 0,
                "walking_total_minutes": walking_total,
                "total_options": 0,
                "message": f"No UPSI campus bus service on Sunday. Estimated walking time: ~{walking_total} min.",
                "solutions": []
            }

        stop_to_routes = defaultdict(set)
        for route_name, stop_list in active_routes.items():
            for s in stop_list:
                stop_to_routes[s].add(route_name)

        solutions = []

        # 1. Direct routes search
        direct_routes = []
        for route_name, stops in active_routes.items():
            if origin in stops and destination in stops:
                indices_origin = [i for i, x in enumerate(stops) if x == origin]
                indices_dest = [i for i, x in enumerate(stops) if x == destination]

                best_path = []
                for o_idx in indices_origin:
                    for d_idx in indices_dest:
                        path = self._extract_forward_path(stops, o_idx, d_idx)
                        if path and (not best_path or len(path) < len(best_path)):
                            best_path = path

                if len(best_path) >= 2:
                    seg_len = len(best_path) - 1
                    dist_km = self._segment_distance_km(best_path)
                    ride_time = max(2, round((dist_km / self.AVG_BUS_SPEED_KMH) * 60.0 + seg_len * self.DWELL_MIN_PER_STOP))
                    total_time = ride_time

                    if total_time < walking_total - 2:
                        advice = f"Bus is recommended (~{walking_total - total_time} min faster than walking)"
                    elif abs(total_time - walking_total) <= 2:
                        advice = "Bus ride and walking have comparable durations"
                    else:
                        advice = f"Walking is faster (~{total_time - walking_total} min faster than bus)"

                    day_str = "Weekday (every 30m)" if resolved_day_type == "weekday" else "Saturday (every 60m)"
                    path_str = " -> ".join(best_path)
                    desc = (f"Direct service on {route_name}: {path_str}\n"
                            f"• Ride duration: ~{ride_time} min ({seg_len} stops, {dist_km:.1f} km)\n"
                            f"• 🚶 Walking alternative: ~{walking_total} min\n"
                            f"• Frequency: {day_str}")

                    direct_routes.append({
                        "type": "DIRECT",
                        "route": route_name,
                        "path_stops": best_path,
                        "stops_count": seg_len,
                        "distance_km": round(dist_km, 2),
                        "ride_duration_minutes": ride_time,
                        "wait_time_minutes": 0,
                        "est_duration_minutes": total_time,
                        "walking_time_minutes": walking_total,
                        "headway_minutes": headway_minutes,
                        "advice": advice,
                        "description": desc
                    })

        direct_routes.sort(key=lambda x: x["est_duration_minutes"])
        solutions.extend(direct_routes)

        # 2. Transfer routes search (1 transfer)
        transfer_routes = []
        seen_transfers = set()
        for r1 in stop_to_routes.get(origin, []):
            stops_r1 = active_routes[r1]
            for r2 in stop_to_routes.get(destination, []):
                if r1 == r2:
                    continue
                stops_r2 = active_routes[r2]

                common_stops = set(stops_r1).intersection(set(stops_r2))
                for transfer_station in common_stops:
                    if transfer_station == origin or transfer_station == destination:
                        continue

                    leg1_path = []
                    for o_idx in [i for i, x in enumerate(stops_r1) if x == origin]:
                        for t_idx in [i for i, x in enumerate(stops_r1) if x == transfer_station]:
                            p = self._extract_forward_path(stops_r1, o_idx, t_idx)
                            if p and (not leg1_path or len(p) < len(leg1_path)):
                                leg1_path = p

                    leg2_path = []
                    for t_idx in [i for i, x in enumerate(stops_r2) if x == transfer_station]:
                        for d_idx in [i for i, x in enumerate(stops_r2) if x == destination]:
                            p = self._extract_forward_path(stops_r2, t_idx, d_idx)
                            if p and (not leg2_path or len(p) < len(leg2_path)):
                                leg2_path = p

                    if len(leg1_path) >= 2 and len(leg2_path) >= 2:
                        key = (r1, transfer_station, r2)
                        if key in seen_transfers:
                            continue
                        seen_transfers.add(key)

                        leg1_stops = len(leg1_path) - 1
                        leg2_stops = len(leg2_path) - 1
                        total_stops = leg1_stops + leg2_stops
                        dist_km = self._segment_distance_km(leg1_path) + self._segment_distance_km(leg2_path)
                        ride_time = max(4, round((dist_km / self.AVG_BUS_SPEED_KMH) * 60.0 + total_stops * self.DWELL_MIN_PER_STOP))
                        total_time = ride_time + transfer_wait_minutes

                        if total_time < walking_total - 3:
                            advice = f"Bus transfer is recommended (~{walking_total - total_time} min faster than walking)"
                        elif total_time > walking_total + 2:
                            advice = f"Walking is faster (~{total_time - walking_total} min faster than transfer wait)"
                        else:
                            advice = "Transfer and walking take similar time"

                        day_str = "Weekday (~15 min wait)" if resolved_day_type == "weekday" else "Saturday (~30 min wait)"
                        desc = (f"Transfer at [{transfer_station}]:\n"
                                f"1. {r1}: {' -> '.join(leg1_path)}\n"
                                f"2. {r2}: {' -> '.join(leg2_path)}\n"
                                f"• Ride: ~{ride_time} min + Transfer wait: ~{transfer_wait_minutes} min ({day_str})\n"
                                f"• 🚶 Full walk alternative: ~{walking_total} min")

                        transfer_routes.append({
                            "type": "TRANSFER",
                            "route_first": r1,
                            "transfer_stop": transfer_station,
                            "route_second": r2,
                            "leg1_path": leg1_path,
                            "leg2_path": leg2_path,
                            "leg1_stops": leg1_stops,
                            "leg2_stops": leg2_stops,
                            "total_stops": total_stops,
                            "distance_km": round(dist_km, 2),
                            "ride_duration_minutes": ride_time,
                            "wait_time_minutes": transfer_wait_minutes,
                            "est_duration_minutes": total_time,
                            "walking_time_minutes": walking_total,
                            "headway_minutes": headway_minutes,
                            "advice": advice,
                            "description": desc
                        })

        transfer_routes.sort(key=lambda x: x["est_duration_minutes"])
        solutions.extend(transfer_routes[:3])

        return {
            "origin": origin,
            "destination": destination,
            "day_type": resolved_day_type,
            "headway_minutes": headway_minutes,
            "walking_total_minutes": walking_total,
            "total_options": len(solutions),
            "solutions": solutions
        }

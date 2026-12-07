"""
SmartBus UPSI — Neural & Dense Semantic Chatbot Engine
Phase 3: Lightweight Self-Hosted Semantic QA & Dense Retrieval Engine
Powered by Sentence-Transformers (paraphrase-multilingual-MiniLM-L12-v2)
Supports Multi-lingual (EN/MS/ZH) Fuzzy Intent, Landmark Mapping & Dynamic Route Navigation
Memory Footprint: ~100-150MB (Render 512MB 100% Compatible)
"""

import json
import os
import re
import sys
import numpy as np
from src.routing.route_recommender import RouteRecommender

# Reconfigure stdout for utf-8 on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'


class LandmarkMapper:
    """Fuzzy mapping from natural language landmarks to official UPSI bus stops (synced with RouteData.kt)"""
    LANDMARK_MAP = {
        # KAB: Kolej Aminuddin Baki
        'kab': 'KAB', 'kab kz': 'KAB', 'kz': 'KAB', 'kolej zaba': 'KAB', 'kolej aminuddin baki': 'KAB', 'kolej aminuddin': 'KAB',
        'hostel 1': 'KAB', 'asrama kab': 'KAB', '第一宿舍': 'KAB', '主宿舍': 'KAB',
        'kolej ab': 'KAB', 'aminuddin baki': 'KAB', 'hostel': 'KAB', 'asrama': 'KAB', '宿舍': 'KAB', 'dorm': 'KAB',

        # KHAR: Kolej Harun Aminurrashid
        'khar': 'KHAR', 'kolej harun': 'KHAR', 'harun aminurrashid': 'KHAR',
        'asrama khar': 'KHAR', '第三宿舍': 'KHAR', 'kolej haruan': 'KHAR',

        # KUO: Kolej Ungku Omar
        'kuo': 'KUO', 'kolej ungku omar': 'KUO', 'ungku omar': 'KUO',
        'hostel kuo': 'KUO', 'asrama kuo': 'KUO', '第二宿舍': 'KUO',

        # SS: Scholar Suites & Stadium
        'ss': 'SS', 'scholar suites': 'SS', 'scholar suite': 'SS', 'stadium': 'SS',
        'padang': 'SS', 'sports center': 'SS', 'gym': 'SS', 'sukan': 'SS',
        '操场': 'SS', '体育馆': 'SS', '大操场': 'SS', '运动场': 'SS',

        # KA: Kompleks Akademik
        'ka': 'KA', 'kompleks akademik': 'KA', 'kompleks academic': 'KA', 'academic complex': 'KA',
        'fakulti': 'KA', 'kelas': 'KA', '教学楼': 'KA', '学术楼': 'KA',
        'library': 'KA', 'perpustakaan': 'KA', '图书馆': 'KA',

        # DKP: Dewan Kuliah Pusat
        'dkp': 'DKP', 'dewan kuliah pusat': 'DKP', 'lecture hall': 'DKP',
        'dewan kuliah': 'DKP', 'ksas': 'DKP', '阶梯教室': 'DKP', '大讲堂': 'DKP',

        # DTC: Dewan Tuanku Canselor
        'dtc': 'DTC', 'dewan tuanku canselor': 'DTC', 'tuanku canselor': 'DTC',
        'canselor': 'DTC', '大礼堂': 'DTC',

        # PT: Pintu Timur
        'pt': 'PT', 'pintu timur': 'PT', 'east gate': 'PT', '东门': 'PT',
        'main gate': 'PT', '校门': 'PT',

        # TB: Taman Bahtera
        'tb': 'TB', 'taman bahtera': 'TB', 'bahtera': 'TB', '花园': 'TB',

        # PC: Proton City
        'pc': 'PC', 'proton city': 'PC', 'protoncity': 'PC', 'proton': 'PC', '宝腾城': 'PC'
    }

    @classmethod
    def resolve_route(cls, text: str) -> str:
        t = text.lower()
        m = re.search(r'\b(?:laluan|route|l)\s*(\d{1,2})\b', t)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 18:
                return f"Laluan {num}"
        if 'shuttle' in t:
            if 'kuo' in t:
                return 'Shuttle Campus KUO'
            return 'Shuttle Campus KAB'
        return ''

    @classmethod
    def resolve(cls, text: str) -> list:
        found_stops = []
        found_positions = []
        text_lower = text.lower()
        
        # Sort keys by length descending to match longest phrases first
        sorted_keys = sorted(cls.LANDMARK_MAP.keys(), key=len, reverse=True)
        for key in sorted_keys:
            has_cjk = bool(re.search(r'[\u4e00-\u9fff]', key))
            pos = -1
            if has_cjk:
                # CJK characters don't have word boundaries; use plain substring
                pos = text_lower.find(key)
            else:
                match = re.search(r'\b' + re.escape(key) + r'\b', text_lower)
                if match:
                    pos = match.start()
                elif len(key) > 3:
                    pos = text_lower.find(key)
            if pos >= 0:
                target_stop = cls.LANDMARK_MAP[key]
                if target_stop not in found_stops:
                    found_stops.append(target_stop)
                    found_positions.append(pos)
        
        # Sort by position in user text so origin comes before destination
        if len(found_stops) >= 2:
            paired = sorted(zip(found_positions, found_stops), key=lambda x: x[0])
            found_stops = [stop for _, stop in paired]
        
        return found_stops


class SemanticChatbotEngine:
    def __init__(self, kb_path: str = 'data/chatbot/upsi_knowledge_base.json',
                 embeddings_path: str = 'models/kb_embeddings.npy',
                 index_map_path: str = 'models/kb_index_map.json'):
        cur = os.path.abspath(__file__)
        while os.path.basename(cur) != 'smartbus-ai' and os.path.dirname(cur) != cur:
            cur = os.path.dirname(cur)
        base_dir = cur if os.path.basename(cur) == 'smartbus-ai' else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.resolved_kb = kb_path if os.path.isabs(kb_path) else os.path.join(base_dir, kb_path)
        self.resolved_emb = embeddings_path if os.path.isabs(embeddings_path) else os.path.join(base_dir, embeddings_path)
        self.resolved_map = index_map_path if os.path.isabs(index_map_path) else os.path.join(base_dir, index_map_path)
        
        self.recommender = RouteRecommender()
        self.kb = []
        if os.path.exists(self.resolved_kb):
            with open(self.resolved_kb, 'r', encoding='utf-8') as f:
                self.kb = json.load(f)
        
        self.model = None
        self.embeddings = None
        self.index_map = []
        self._init_model_and_embeddings()

    def _init_model_and_embeddings(self):
        """Load lightweight TF-IDF index (<2MB RAM, Render 512MB safe), or optional SentenceTransformer."""
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        use_neural = os.environ.get('ENABLE_NEURAL_EMBEDDINGS', 'true').lower() == 'true'

        if use_neural:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"[*] SemanticChatbotEngine: Loading model '{MODEL_NAME}'...")
                self.model = SentenceTransformer(MODEL_NAME)
                print(f"[OK] SemanticChatbotEngine: SentenceTransformer loaded.")
            except Exception as e:
                print(f"[!] Warning: SentenceTransformer could not be loaded: {e}. Using TF-IDF.")
                self.model = None
        else:
            self.model = None

        if self.model is not None and os.path.exists(self.resolved_emb) and os.path.exists(self.resolved_map):
            try:
                self.embeddings = np.load(self.resolved_emb)
                with open(self.resolved_map, 'r', encoding='utf-8') as f:
                    self.index_map = json.load(f)
            except Exception:
                self.embeddings = None

        if self.model is not None and (self.embeddings is None or len(self.index_map) == 0):
            self._build_embeddings_in_memory()

        # Always build ultra-lightweight TF-IDF index (~1-2 MB RAM) for fast multilingual matching
        self._build_tfidf_index()

    def _build_tfidf_index(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            corpus_texts = []
            self.index_map = []
            for kb_idx, item in enumerate(self.kb):
                item_id = item.get('id', str(kb_idx))
                phrases = list(dict.fromkeys(item.get('queries', []) + item.get('keywords', [])))
                for text in phrases:
                    t = text.strip()
                    if t:
                        corpus_texts.append(t.lower())
                        self.index_map.append({"kb_idx": kb_idx, "id": item_id, "text": t})
            if corpus_texts:
                self.tfidf_vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
                self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus_texts)
                print(f"[OK] SemanticChatbotEngine: Lightweight TF-IDF index ready ({len(corpus_texts)} phrases, <2MB RAM).")
        except Exception as e:
            print(f"[!] TF-IDF init warning: {e}")

    def _estimate_bus_eta_to_stop(self, bus: dict, target_stop: str, route_stops: list) -> dict:
        """Compute live distance (km) and ETA (minutes + clock) from a live bus's current GPS to target_stop."""
        import datetime
        lat = float(bus.get('latitude') or 0.0)
        lon = float(bus.get('longitude') or 0.0)
        speed = float(bus.get('speed') or 0.0)
        next_stop = (bus.get('next_stop') or '').strip().upper()
        dist_to_next = float(bus.get('distance_to_next') or 0.0)

        target_coord = self.recommender.STOP_COORDS.get(target_stop)
        if not target_coord:
            return None

        # Calculate route-following distance from bus -> next_stop -> ... -> target_stop
        total_dist_km = None
        if route_stops and target_stop in route_stops:
            if next_stop == target_stop:
                total_dist_km = dist_to_next if dist_to_next > 0 else self.recommender._haversine_km(lat, lon, target_coord[0], target_coord[1])
            elif next_stop in route_stops:
                idx_next = route_stops.index(next_stop)
                # Search forward from idx_next (wrapping around circular route)
                n = len(route_stops)
                acc_km = dist_to_next if dist_to_next > 0 else self.recommender._haversine_km(
                    lat, lon,
                    self.recommender.STOP_COORDS[next_stop][0],
                    self.recommender.STOP_COORDS[next_stop][1]
                )
                stops_away = 1
                found = False
                for step in range(1, n):
                    cur_i = (idx_next + step - 1) % n
                    nxt_i = (idx_next + step) % n
                    s1, s2 = route_stops[cur_i], route_stops[nxt_i]
                    if s1 == s2:
                        continue
                    c1 = self.recommender.STOP_COORDS.get(s1)
                    c2 = self.recommender.STOP_COORDS.get(s2)
                    if c1 and c2:
                        acc_km += self.recommender._haversine_km(c1[0], c1[1], c2[0], c2[1])
                    stops_away += 1
                    if s2 == target_stop:
                        found = True
                        break
                if found:
                    total_dist_km = acc_km + (stops_away * 0.15)  # add ~0.15 km equivalent for dwell/turns

        if total_dist_km is None:
            if lat != 0.0 and lon != 0.0:
                total_dist_km = self.recommender._haversine_km(lat, lon, target_coord[0], target_coord[1])
            else:
                total_dist_km = 2.0

        # Effective speed calibrated to UPSI conditions (cross-campus ~19 km/h, intra-campus ~24 km/h)
        now_dt = datetime.datetime.now()
        is_rush = now_dt.hour in [8, 9, 12, 13, 16, 17, 18]
        default_spd = 19.0 if is_rush else 24.0
        eff_speed = (0.45 * speed + 0.55 * default_spd) if speed >= 5.0 else default_spd
        eta_mins = max(1, int(round((total_dist_km / eff_speed) * 60.0)))
        arr_clock = (now_dt + datetime.timedelta(minutes=eta_mins)).strftime('%H:%M')

        return {
            'bus_id': bus.get('id', 'BUS'),
            'route_name': bus.get('route_name', ''),
            'speed': round(speed, 1),
            'next_stop': next_stop or '--',
            'dist_km': round(total_dist_km, 2),
            'eta_minutes': eta_mins,
            'arrival_clock': arr_clock,
            'status': bus.get('status', 'Offline')
        }

    def _find_live_buses_for_route(self, route_name: str, live_buses: list) -> list:
        if not live_buses:
            return []
        rn = route_name.strip().lower()
        return [b for b in live_buses if (b.get('route_name') or '').strip().lower() == rn]

    def _format_live_pickup_line(self, origin: str, route_name: str, route_stops: list, live_buses: list, lang: str) -> str:
        if not live_buses:
            return ""
        matched = self._find_live_buses_for_route(route_name, live_buses)
        working = [b for b in matched if (b.get('status') or '').strip().lower() == 'working']
        if working:
            best_eta = None
            for b in working:
                info = self._estimate_bus_eta_to_stop(b, origin, route_stops)
                if info and (best_eta is None or info['eta_minutes'] < best_eta['eta_minutes']):
                    best_eta = info
            if best_eta:
                if lang == 'zh':
                    return (f"\n📡 **实时来车（{best_eta['bus_id']}）**：正前往 **{best_eta['next_stop']}**，"
                            f"预计 **~{best_eta['eta_minutes']} 分钟（{best_eta['arrival_clock']}）** 到 **{origin}**")
                elif lang == 'ms':
                    return (f"\n📡 **Bas Langsung ({best_eta['bus_id']})**: Ke **{best_eta['next_stop']}**, "
                            f"tiba di **{origin}** dalam **~{best_eta['eta_minutes']} min ({best_eta['arrival_clock']})**")
                else:
                    return (f"\n📡 **Live Pickup ({best_eta['bus_id']})**: Heading to **{best_eta['next_stop']}**, "
                            f"arrives **{origin}** in **~{best_eta['eta_minutes']} min ({best_eta['arrival_clock']})**")
        elif matched:
            st = matched[0].get('status', 'Offline')
            if lang == 'zh':
                return f"\n📡 **{route_name}**（{matched[0].get('id')}）：目前 **{st}**"
            elif lang == 'ms':
                return f"\n📡 **{route_name}** ({matched[0].get('id')}): **{st}**"
            else:
                return f"\n📡 **{route_name}** ({matched[0].get('id')}): **{st}**"
        return ""

    def _build_embeddings_in_memory(self):
        corpus_texts = []
        self.index_map = []
        for kb_idx, item in enumerate(self.kb):
            item_id = item.get('id', str(kb_idx))
            phrases = list(dict.fromkeys(item.get('queries', []) + item.get('keywords', [])))
            for text in phrases:
                text_clean = text.strip()
                if text_clean:
                    corpus_texts.append(text_clean)
                    self.index_map.append({
                        "kb_idx": kb_idx,
                        "id": item_id,
                        "text": text_clean
                    })

        if corpus_texts and self.model is not None:
            self.embeddings = np.array(
                self.model.encode(corpus_texts, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32
            )
            print(f"[OK] Generated {self.embeddings.shape[0]} embeddings in memory.")

    def _query_cloud_llm_fallback(self, user_text: str, lang: str, live_buses: list) -> str:
        """
        Optional free Cloud LLM fallback (Gemini or Groq via env vars) for open-ended questions
        not matched by the deterministic route/live-bus engine or KB.
        Returns empty string if no API key is configured or request fails.
        """
        gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
        groq_key = os.environ.get('GROQ_API_KEY', '').strip()
        if not gemini_key and not groq_key:
            return ""

        import requests
        lang_label = {'zh': 'Simplified Chinese', 'ms': 'Bahasa Melayu', 'en': 'English'}.get(lang, 'English')
        stops_desc = ", ".join([f"{k} ({v})" for k, v in self.recommender.STOP_NAMES.items()])
        working_buses = [
            f"{b.get('route_name')} ({b.get('id')}, next {b.get('next_stop')}, {b.get('speed')} km/h)"
            for b in (live_buses or [])
            if (b.get('status') or '').lower() == 'working'
        ]
        live_summary = "; ".join(working_buses[:5]) if working_buses else "No buses currently reported as Working."

        system_prompt = (
            "You are the SmartBus UPSI AI Assistant for Universiti Pendidikan Sultan Idris (UPSI). "
            f"Reply in {lang_label}. Keep replies concise (2-4 short sentences or bullet points), friendly, and easy to scan on a phone. "
            "Do NOT use markdown backticks (`). "
            f"Official stops: {stops_desc}. "
            "Operating hours: Weekdays 07:00-22:00 (every 30 min), Saturday 08:00-20:00 (every 60 min), Sunday no service. "
            f"Current live buses: {live_summary}. "
            "Do NOT invent fake bus routes, stops, or schedules. If the user wants campus route directions, suggest asking e.g. 'KAB to PT'."
        )

        try:
            if gemini_key:
                for model_id in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={gemini_key}"
                    payload = {
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                        "generationConfig": {"maxOutputTokens": 300, "temperature": 0.4}
                    }
                    r = requests.post(url, json=payload, timeout=10)
                    if r.status_code == 200:
                        data = r.json()
                        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    print(f"[!] Gemini API ({model_id}) returned {r.status_code}: {r.text[:160]}")
                    if r.status_code in (400, 401, 402, 403):
                        break  # Billing/auth issue applies across models; avoid redundant calls

            if groq_key:
                url = "https://api.groq.com/openai/v1/chat/completions"
                headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
                payload = {
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text}
                    ],
                    "max_tokens": 300,
                    "temperature": 0.4
                }
                r = requests.post(url, headers=headers, json=payload, timeout=10)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"].strip()
                print(f"[!] Groq API returned {r.status_code}: {r.text[:160]}")
        except Exception as e:
            print(f"[!] Cloud LLM fallback skipped: {e}")
        return ""

    def _build_live_eta_reply(self, target_stop: str, live_buses: list, lang: str, custom_routes: dict = None) -> str:
        """Build a concise real-time response for 'Next bus?' / live location queries when live_buses is supplied."""
        if not live_buses:
            return ""

        resolved_day, active_routes = self.recommender._resolve_active_routes(custom_routes=custom_routes)
        working = [b for b in live_buses if (b.get('status') or '').strip().lower() == 'working']

        if resolved_day == 'sunday':
            if lang == 'zh':
                return "📅 今天是周日，UPSI 校园巴士暂停营运。"
            if lang == 'ms':
                return "📅 Hari ini Ahad — tiada perkhidmatan bas kampus UPSI."
            return "📅 Today is **Sunday** — campus buses do not operate on Sundays."

        sched_note = {
            'zh': "平日每 30 分钟一班" if resolved_day == 'weekday' else "周六每 60 分钟一班",
            'ms': "Setiap 30 min (hari biasa)" if resolved_day == 'weekday' else "Setiap 60 min (Sabtu)",
            'en': "Every 30 min (Weekday)" if resolved_day == 'weekday' else "Every 60 min (Saturday)"
        }[lang]

        if not working:
            idle_cnt = len(live_buses)
            if lang == 'zh':
                return f"📡 当前暂无运行中巴士（{idle_cnt} 辆车处于 **IDLE/休息**）。\n⏰ 班次：{sched_note}"
            if lang == 'ms':
                return f"📡 Tiada bas sedang bergerak sekarang ({idle_cnt} bas **IDLE/Rehat**).\n⏰ Jadual: {sched_note}"
            return f"📡 No active buses on the road right now ({idle_cnt} buses **IDLE/Resting**).\n⏰ Schedule: {sched_note}"

        if target_stop:
            arrivals = []
            for b in working:
                r_name = b.get('route_name', '')
                r_stops = active_routes.get(r_name, [])
                if r_stops and target_stop not in r_stops:
                    continue
                info = self._estimate_bus_eta_to_stop(b, target_stop, r_stops)
                if info:
                    arrivals.append(info)
            arrivals.sort(key=lambda x: x['eta_minutes'])

            if arrivals:
                lines = []
                for a in arrivals[:2]:
                    if lang == 'zh':
                        lines.append(f"• **{a['route_name'] or a['bus_id']}**（{a['bus_id']}）：约 **{a['eta_minutes']} 分钟（{a['arrival_clock']}）** 到")
                    elif lang == 'ms':
                        lines.append(f"• **{a['route_name'] or a['bus_id']}** ({a['bus_id']}): ~**{a['eta_minutes']} min ({a['arrival_clock']})**")
                    else:
                        lines.append(f"• **{a['route_name'] or a['bus_id']}** ({a['bus_id']}): **~{a['eta_minutes']} min ({a['arrival_clock']})**")
                header = {
                    'zh': f"⏱️ **前往 {target_stop} 的最近来车：**",
                    'ms': f"⏱️ **Bas terdekat ke {target_stop}:**",
                    'en': f"⏱️ **Next bus to {target_stop}:**"
                }[lang]
                return header + "\n" + "\n".join(lines)

        lines = []
        for b in working[:3]:
            r_name = b.get('route_name') or b.get('id', 'Bus')
            nxt = b.get('next_stop') or '--'
            dist = round(float(b.get('distance_to_next') or 0.0), 1)
            spd = int(round(float(b.get('speed') or 0.0)))
            lines.append(f"• **{r_name}** ({b.get('id', 'BUS')}): → **{nxt}** (~{dist} km, {spd} km/h)")
        header = {
            'zh': f"🚌 **当前运行中巴士（{len(working)} 辆）：**",
            'ms': f"🚌 **Bas aktif sekarang ({len(working)}):**",
            'en': f"🚌 **Active buses right now ({len(working)}):**"
        }[lang]
        return header + "\n" + "\n".join(lines)

    def _detect_lang(self, text: str) -> str:
        if re.search(r'[\u4e00-\u9fff]', text):
            return 'zh'
        text_lower = text.lower()
        ms_keywords = [
            'bila', 'bas', 'kat mana', 'mana', 'jadual', 'perjalanan', 'terima kasih',
            'tolong', 'hai', 'ada', 'ke mana', 'pukul', 'berapa', 'laluan', 'berhenti',
            'hendak', 'pergi', 'macam mana', 'kolej', 'asrama', 'pemandu', 'siapa',
            'hebat', 'pandai', 'bagus', 'tak', 'sesak', 'ramai', 'sampai', 'hujan'
        ]
        for kw in ms_keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                return 'ms'
        return 'en'

    def process(self, user_text: str, context: dict = None) -> dict:
        if not user_text or not user_text.strip():
            return {
                'status': 'success',
                'intent': 'empty',
                'confidence': 0.0,
                'entities': {},
                'response': 'Please ask a question about UPSI bus routes, schedules, or stops.'
            }

        lang = self._detect_lang(user_text)
        detected_stops = LandmarkMapper.resolve(user_text)
        detected_route = LandmarkMapper.resolve_route(user_text)

        ctx = context or {}
        current_stop = (ctx.get('current_stop') or '').strip().upper()
        custom_routes = ctx.get('custom_routes')
        live_buses = ctx.get('live_buses') or []

        # Auto-pair current_stop with single destination stop when user asks "how to go to X?"
        if len(detected_stops) == 1 and current_stop and current_stop != detected_stops[0]:
            has_go_cue = any(w in user_text.lower() for w in [
                'go', 'to', 'from', 'how', 'bus', 'route', 'get', 'reach', 'way',
                'ke', 'pergi', 'macam mana', 'naik', 'bas',
                '怎么', '去', '坐', '搭', '路线', '到'
            ])
            if has_go_cue:
                detected_stops = [current_stop, detected_stops[0]]

        # 0. Specific Route Query (e.g. "Laluan 6", "Shuttle Campus KAB")
        if detected_route and len(detected_stops) < 2:
            r_info = self.recommender.get_route_info(detected_route, custom_routes=custom_routes)
            if r_info:
                r_name = r_info['route']
                r_stops = " → ".join(r_info['stops'])
                is_sat = r_info['schedule'] == 'SATURDAY'
                if lang == 'zh':
                    sched = "周六班次（08:00-20:00，每60分钟一班）" if is_sat else "工作日班次（07:00-22:00，每30分钟一班）"
                    resp = f"🚌 **{r_name}** 路线详情：\n• 停靠站点：{r_stops}\n• ⏰ 运行时间：{sched}"
                elif lang == 'ms':
                    sched = "Sabtu (08:00-20:00, setiap 60 min)" if is_sat else "Hari Biasa (07:00-22:00, setiap 30 min)"
                    resp = f"🚌 Maklumat Laluan **{r_name}**：\n• Hentian: {r_stops}\n• ⏰ Jadual: {sched}"
                else:
                    sched = "Saturday (08:00-20:00, every 60 min)" if is_sat else "Weekday (07:00-22:00, every 30 min)"
                    resp = f"🚌 **{r_name}** Route Details:\n• Stops: {r_stops}\n• ⏰ Schedule: {sched}"
                return {
                    'status': 'success',
                    'intent': 'route_info',
                    'confidence': 0.96,
                    'language': lang,
                    'entities': {'stops': detected_stops, 'routes': [r_name]},
                    'response': resp
                }

        # 1. Dynamic Route Guidance Trigger (If user specifies 2 landmarks/stops)
        if len(detected_stops) >= 2:
            origin, dest = detected_stops[0], detected_stops[1]
            rec_result = self.recommender.recommend(origin, dest, custom_routes=custom_routes)
            solutions = rec_result.get('solutions', [])

            if rec_result.get('day_type') == 'sunday':
                walk_m = rec_result.get('walking_total_minutes', 15)
                if lang == 'zh':
                    resp = f"📅 今天是周日，UPSI 校内巴士暂停营运。\n• 从 **{origin}** 步行前往 **{dest}** 约需 **{walk_m} 分钟**。"
                elif lang == 'ms':
                    resp = f"📅 Hari ini Ahad, tiada perkhidmatan bas kampus UPSI.\n• Berjalan kaki dari **{origin}** ke **{dest}** mengambil masa ~**{walk_m} minit**."
                else:
                    resp = f"📅 Today is Sunday — UPSI campus buses do not operate on Sundays.\n• Walking from **{origin}** to **{dest}** takes ~**{walk_m} min**."
                return {
                    'status': 'success',
                    'intent': 'route_recommendation',
                    'confidence': 0.98,
                    'language': lang,
                    'entities': {'stops': [origin, dest]},
                    'response': resp
                }

            if solutions:
                best = solutions[0]
                is_direct = best.get('type') == 'DIRECT'
                ride_m = best.get('ride_duration_minutes', best.get('est_duration_minutes', 5))
                walk_m = best.get('walking_time_minutes', 15)
                
                is_asking_time = any(w in user_text.lower() for w in ['time', 'when', 'bila', 'pukul', 'schedule', 'timetable', '几点', '时间', '班次', '什么时候'])
                
                time_info_zh = "\n• ⏰ 班次时间：平日 07:00-22:00（每30分钟一班），周六 08:00-20:00（每60分钟一班）" if is_asking_time else ""
                time_info_ms = "\n• ⏰ Waktu Operasi: Hari biasa 07:00-22:00 (setiap 30 min), Sabtu 08:00-20:00 (setiap 60 min)" if is_asking_time else ""
                time_info_en = "\n• ⏰ Timetable: Weekdays 07:00-22:00 (every 30 min), Saturday 08:00-20:00 (every 60 min)" if is_asking_time else ""

                path_str = " → ".join(best.get('path_stops', [])) if is_direct else ""
                alt_routes = [s.get('route') for s in solutions[1:3] if s.get('type') == 'DIRECT' and s.get('route')]
                live_route_name = best.get('route', '') if is_direct else best.get('route_first', '')
                live_route_stops = (
                    (custom_routes or {}).get(live_route_name)
                    or best.get('path_stops')
                    or best.get('leg1_path')
                    or []
                )
                live_pickup_line = self._format_live_pickup_line(origin, live_route_name, live_route_stops, live_buses, lang)

                if lang == 'zh':
                    if is_direct:
                        walk_note = f"⚡ **比步行省约 {max(1, walk_m - ride_m)} 分钟**（步行 ~{walk_m} 分钟）" if walk_m > ride_m + 2 else f"🚶 步行约 {walk_m} 分钟"
                        alt_str = f"\n🔄 备选：{', '.join(alt_routes)}" if alt_routes else ""
                        resp = (
                            f"🚌 **直达 {best.get('route')} · 约 {ride_m} 分钟**\n"
                            f"📍 {path_str}（{best.get('stops_count')} 站）\n"
                            f"{walk_note}"
                            f"{live_pickup_line}{alt_str}{time_info_zh}"
                        )
                    else:
                        total_m = best.get('est_duration_minutes', 40)
                        wait_m = best.get('wait_time_minutes', 15)
                        leg1_p = " → ".join(best.get('leg1_path', []))
                        leg2_p = " → ".join(best.get('leg2_path', []))
                        if walk_m < total_m:
                            headline = f"🚶 **最快建议：步行（约 {walk_m} 分钟）**\n换乘巴士共需 **~{total_m} 分钟**（车程 {ride_m} 分 + 等车 {wait_m} 分）"
                        else:
                            headline = f"🚌 **在 {best.get('transfer_stop')} 换乘 · 约 {total_m} 分钟**\n⏱ 车程 {ride_m} 分 + 等车 {wait_m} 分（步行约 {walk_m} 分钟）"
                        resp = (
                            f"{headline}\n\n"
                            f"1. **{best.get('route_first')}**：{leg1_p}\n"
                            f"2. **{best.get('route_second')}**：{leg2_p}"
                            f"{live_pickup_line}{time_info_zh}"
                        )
                elif lang == 'ms':
                    if is_direct:
                        walk_note = f"⚡ **Jimat ~{max(1, walk_m - ride_m)} min** berbanding jalan kaki (~{walk_m} min)" if walk_m > ride_m + 2 else f"🚶 Jalan kaki ~{walk_m} min"
                        alt_str = f"\n🔄 Alternatif: {', '.join(alt_routes)}" if alt_routes else ""
                        resp = (
                            f"🚌 **Naik {best.get('route')} · ~{ride_m} min**\n"
                            f"📍 {path_str} ({best.get('stops_count')} hentian)\n"
                            f"{walk_note}"
                            f"{live_pickup_line}{alt_str}{time_info_ms}"
                        )
                    else:
                        total_m = best.get('est_duration_minutes', 40)
                        wait_m = best.get('wait_time_minutes', 15)
                        leg1_p = " → ".join(best.get('leg1_path', []))
                        leg2_p = " → ".join(best.get('leg2_path', []))
                        if walk_m < total_m:
                            headline = f"🚶 **Paling Pantas: Jalan Kaki (~{walk_m} min)**\nPertukaran bas ambil **~{total_m} min** ({ride_m}m perjalanan + {wait_m}m tunggu)."
                        else:
                            headline = f"🚌 **Tukar di {best.get('transfer_stop')} · ~{total_m} min**\n⏱ {ride_m}m perjalanan + {wait_m}m tunggu (Jalan kaki ~{walk_m} min)"
                        resp = (
                            f"{headline}\n\n"
                            f"1. **{best.get('route_first')}**: {leg1_p}\n"
                            f"2. **{best.get('route_second')}**: {leg2_p}"
                            f"{live_pickup_line}{time_info_ms}"
                        )
                else:
                    if is_direct:
                        walk_note = f"⚡ **Saves ~{max(1, walk_m - ride_m)} min** vs walking (~{walk_m} min)" if walk_m > ride_m + 2 else f"🚶 Walking takes ~{walk_m} min"
                        alt_str = f"\n🔄 Also: {', '.join(alt_routes)}" if alt_routes else ""
                        resp = (
                            f"🚌 **Take {best.get('route')} · ~{ride_m} min**\n"
                            f"📍 {path_str} ({best.get('stops_count')} stops)\n"
                            f"{walk_note}"
                            f"{live_pickup_line}{alt_str}{time_info_en}"
                        )
                    else:
                        total_m = best.get('est_duration_minutes', 40)
                        wait_m = best.get('wait_time_minutes', 15)
                        leg1_p = " → ".join(best.get('leg1_path', []))
                        leg2_p = " → ".join(best.get('leg2_path', []))
                        if walk_m < total_m:
                            headline = f"🚶 **Fastest: Walk (~{walk_m} min)**\nTransfer bus takes **~{total_m} min** ({ride_m}m ride + {wait_m}m wait)."
                        else:
                            headline = f"🚌 **Transfer at {best.get('transfer_stop')} · ~{total_m} min**\n⏱ {ride_m}m ride + {wait_m}m wait (Walk ~{walk_m} min)"
                        resp = (
                            f"{headline}\n\n"
                            f"1. **{best.get('route_first')}**: {leg1_p}\n"
                            f"2. **{best.get('route_second')}**: {leg2_p}"
                            f"{live_pickup_line}{time_info_en}"
                        )

                route_entities = [best.get('route')] if is_direct else [best.get('route_first'), best.get('route_second')]
                return {
                    'status': 'success',
                    'intent': 'route_recommendation',
                    'confidence': 0.98,
                    'language': lang,
                    'entities': {'stops': [origin, dest], 'routes': [r for r in route_entities if r]},
                    'response': resp
                }

        # 1B. Single stop query (e.g. "Which bus goes to TB?", "去 Proton City 坐什么车？")
        if len(detected_stops) == 1:
            target_stop = detected_stops[0]
            has_route_cue = any(w in user_text.lower() for w in [
                'bus', 'route', 'which', 'go', 'to', 'stop', 'pass', 'reach',
                'bas', 'laluan', 'mana', 'ke', 'pergi', 'hentian',
                '坐', '车', '巴士', '路线', '去', '经过', '哪路', '站'
            ])
            if has_route_cue:
                stop_info = self.recommender.get_routes_for_stop(target_stop, custom_routes=custom_routes)
                routes_map = stop_info.get('routes', {})
                stop_full = stop_info.get('stop_name', target_stop)
                if stop_info.get('day_type') == 'sunday':
                    if lang == 'zh':
                        resp = f"📅 今天是周日，UPSI 校内巴士暂停营运（包括前往 **{target_stop} - {stop_full}** 的班次）。"
                    elif lang == 'ms':
                        resp = f"📅 Hari ini Ahad, tiada perkhidmatan bas ke **{target_stop} ({stop_full})**."
                    else:
                        resp = f"📅 Today is Sunday — there is no bus service to **{target_stop} ({stop_full})**."
                elif routes_map:
                    lines = [f"• **{r_name}**: {' → '.join(r_stops)}" for r_name, r_stops in routes_map.items()]
                    joined = "\n".join(lines)
                    # Check live buses serving this stop
                    live_lines = []
                    for r_name, r_stops in routes_map.items():
                        line = self._format_live_pickup_line(target_stop, r_name, r_stops, live_buses, lang)
                        if line and ("📡 **实时来车" in line or "📡 **Bas Langsung" in line or "📡 **Live Pickup" in line):
                            live_lines.append(line.strip())
                    live_block = ("\n\n" + "\n".join(live_lines)) if live_lines else ""
                    if lang == 'zh':
                        resp = f"🚌 经过 **{target_stop}（{stop_full}）** 的路线（共 {len(routes_map)} 条）：\n{joined}{live_block}\n\n💡 试试问：\"KAB 到 {target_stop}\""
                    elif lang == 'ms':
                        resp = f"🚌 **{len(routes_map)}** laluan melalui **{target_stop} ({stop_full})**:\n{joined}{live_block}\n\n💡 Cuba tanya: \"KAB ke {target_stop}\""
                    else:
                        resp = f"🚌 **{len(routes_map)}** routes serve **{target_stop} ({stop_full})**:\n{joined}{live_block}\n\n💡 Try: \"KAB to {target_stop}\""
                else:
                    resp = f"No active routes found serving {target_stop} today."

                return {
                    'status': 'success',
                    'intent': 'stop_routes',
                    'confidence': 0.94,
                    'language': lang,
                    'entities': {'stops': [target_stop], 'routes': list(routes_map.keys())},
                    'response': resp
                }

        # 2. Dense Semantic Vector Search using Sentence-Transformers
        best_score = 0.0
        best_item = None
        best_match_meta = None

        if self.model is not None and self.embeddings is not None and len(self.index_map) > 0:
            query_emb = self.model.encode([user_text], normalize_embeddings=True, show_progress_bar=False)
            sims = np.dot(self.embeddings, query_emb[0])
            max_idx = int(np.argmax(sims))
            best_score = float(sims[max_idx])
            best_match_meta = self.index_map[max_idx]
            kb_idx = best_match_meta['kb_idx']
            best_item = self.kb[kb_idx]
        elif self.tfidf_vectorizer is not None and self.tfidf_matrix is not None and len(self.index_map) > 0:
            from sklearn.metrics.pairwise import cosine_similarity
            q_vec = self.tfidf_vectorizer.transform([user_text.lower()])
            sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            max_idx = int(np.argmax(sims))
            best_score = float(sims[max_idx])
            best_match_meta = self.index_map[max_idx]
            kb_idx = best_match_meta['kb_idx']
            best_item = self.kb[kb_idx]

        has_cloud_llm = bool(os.environ.get('GEMINI_API_KEY', '').strip() or os.environ.get('GROQ_API_KEY', '').strip())

        def _format_kb_result(item, score):
            item_id = item.get('id', 'faq')
            if item_id in ('next_bus_eta', 'bus_status_tracking') and live_buses:
                target_stop = detected_stops[0] if detected_stops else current_stop
                live_reply = self._build_live_eta_reply(target_stop, live_buses, lang, custom_routes=custom_routes)
                if live_reply:
                    return {
                        'status': 'success',
                        'intent': item_id,
                        'confidence': round(score, 3),
                        'language': lang,
                        'entities': {'stops': [target_stop] if target_stop else detected_stops},
                        'response': live_reply
                    }

            ans_key = f'answer_{lang}'
            answer_text = item.get(ans_key, item.get('answer_en', ''))

            if detected_stops and item.get('category') in ['timetable', 'eta', 'tracking']:
                stop = detected_stops[0]
                live_reply = self._build_live_eta_reply(stop, live_buses, lang, custom_routes=custom_routes) if live_buses else ""
                if live_reply:
                    answer_text += f"\n\n{live_reply}"
                elif lang == 'zh':
                    answer_text += f"\n\n📍 可在 Live Map 查看前往 **{stop}** 的实时车辆距离。"
                elif lang == 'ms':
                    answer_text += f"\n\n📍 Semak Peta Langsung untuk jarak bas ke **{stop}**."
                else:
                    answer_text += f"\n\n📍 Check the **Live Map** for real-time buses heading to **{stop}**."

            return {
                'status': 'success',
                'intent': item_id,
                'confidence': round(score, 3),
                'language': lang,
                'entities': {'stops': detected_stops},
                'response': answer_text
            }

        # 3. High-confidence KB match goes straight to deterministic KB (no LLM hallucination)
        if best_item and best_score >= (0.72 if has_cloud_llm else 0.35):
            return _format_kb_result(best_item, best_score)

        # 4. If Cloud LLM (Gemini / Groq) is configured, let it answer open-ended / ambiguous queries first
        if has_cloud_llm:
            llm_reply = self._query_cloud_llm_fallback(user_text, lang, live_buses)
            if llm_reply:
                return {
                    'status': 'success',
                    'intent': 'llm_assistant',
                    'confidence': 0.85,
                    'language': lang,
                    'entities': {'stops': detected_stops},
                    'response': llm_reply
                }

        # 5. Word-boundary keyword fallback (used when no LLM key or LLM call failed)
        if best_item is None or best_score < 0.35:
            text_lower = user_text.lower()
            for item in self.kb:
                for kw in item.get('keywords', []):
                    kw_l = kw.lower()
                    if re.search(r'[\u4e00-\u9fff]', kw_l):
                        matched_kw = kw_l in text_lower
                    else:
                        matched_kw = bool(re.search(r'\b' + re.escape(kw_l) + r'\b', text_lower))
                    if matched_kw:
                        best_item = item
                        best_score = max(best_score, 0.70)
                        break
                if best_item and best_score >= 0.70:
                    break

        if best_item and best_score >= 0.45:
            return _format_kb_result(best_item, best_score)

        if lang == 'zh':
            fallback = ("💡 我暂时没有完全理解这句话，你可以向我提问：\n"
                        "• \"去图书馆坐哪一路车？\"\n"
                        "• \"从 KAB 去大操场怎么走？\"\n"
                        "• \"下一班巴士还有多久到？\"\n"
                        "• \"周末的巴士发车时间是什么？\"\n"
                        "• \"怎么联系司机电话？\"")
        elif lang == 'ms':
            fallback = ("💡 Maaf, saya belum memahami sepenuhnya. Anda boleh cuba bertanya:\n"
                        "• \"Bas mana pergi perpustakaan?\"\n"
                        "• \"Dari KAB ke stadium naik apa?\"\n"
                        "• \"Berapa minit lagi bas sampai?\"\n"
                        "• \"Jadual bas hari hujung minggu?\"\n"
                        "• \"Bagaimana hubungi pemandu?\"")
        else:
            fallback = ("💡 I did not quite catch that. You can ask me:\n"
                        "• \"Which bus goes to the library?\"\n"
                        "• \"How to go from KAB to the stadium?\"\n"
                        "• \"When is the next bus arriving?\"\n"
                        "• \"What is the bus frequency on weekdays?\"\n"
                        "• \"How can I call the bus driver?\"")

        return {
            'status': 'success',
            'intent': 'fallback',
            'confidence': round(best_score, 3),
            'language': lang,
            'entities': {'stops': detected_stops},
            'response': fallback
        }
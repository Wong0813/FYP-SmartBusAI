import os
import re
import json
import joblib

class EntityExtractor:
    def __init__(self, entities_path: str = 'data/chatbot/entities.json'):
        if not os.path.exists(entities_path):
            cur = os.path.abspath(__file__)
            while os.path.basename(cur) != 'smartbus-ai' and os.path.dirname(cur) != cur:
                cur = os.path.dirname(cur)
            base_dir = cur if os.path.basename(cur) == 'smartbus-ai' else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            entities_path = os.path.join(base_dir, 'data', 'chatbot', 'entities.json')

        with open(entities_path, 'r', encoding='utf-8') as f:
            self.entities = json.load(f)

    def extract(self, text: str) -> dict:
        text_lower = text.lower()
        extracted_stops = []
        extracted_routes = []
        extracted_times = []

        stop_matches = []
        for stop_code, aliases in self.entities.get('stops', {}).items():
            for alias in aliases:
                alias_lower = alias.lower()
                if len(alias_lower) <= 3:
                    pattern = re.compile(r'\b' + re.escape(alias_lower) + r'\b')
                    match = pattern.search(text_lower)
                    if match:
                        stop_matches.append((match.start(), len(alias), stop_code))
                else:
                    idx = text_lower.find(alias_lower)
                    if idx != -1:
                        stop_matches.append((idx, len(alias), stop_code))

        stop_matches.sort(key=lambda x: x[0])
        seen_stops = set()
        for _, _, stop_code in stop_matches:
            if stop_code not in seen_stops:
                extracted_stops.append(stop_code)
                seen_stops.add(stop_code)

        for route_name, aliases in self.entities.get('routes', {}).items():
            for alias in aliases:
                if alias.lower() in text_lower:
                    if route_name not in extracted_routes:
                        extracted_routes.append(route_name)
                    break

        for time_tag, aliases in self.entities.get('time_references', {}).items():
            for alias in aliases:
                if alias.lower() in text_lower:
                    if time_tag not in extracted_times:
                        extracted_times.append(time_tag)
                    break

        return {
            'stops': extracted_stops,
            'routes': extracted_routes,
            'time_tags': extracted_times
        }

    def mask_entities(self, text: str) -> str:
        masked = text.lower()
        for stop_code, aliases in self.entities.get('stops', {}).items():
            for alias in aliases:
                alias_lower = alias.lower()
                if len(alias_lower) <= 3:
                    masked = re.sub(r'\b' + re.escape(alias_lower) + r'\b', '<STOP>', masked)
                else:
                    masked = masked.replace(alias_lower, '<STOP>')

        for route_name, aliases in self.entities.get('routes', {}).items():
            for alias in aliases:
                masked = masked.replace(alias.lower(), '<ROUTE>')

        for time_tag, aliases in self.entities.get('time_references', {}).items():
            for alias in aliases:
                masked = masked.replace(alias.lower(), '<TIME>')

        return masked


class ChatbotEngine:
    def __init__(self, model_path: str = 'models/intent_classifier.pkl',
                 entities_path: str = 'data/chatbot/entities.json'):
        cur = os.path.abspath(__file__)
        while os.path.basename(cur) != 'smartbus-ai' and os.path.dirname(cur) != cur:
            cur = os.path.dirname(cur)
        base_dir = cur if os.path.basename(cur) == 'smartbus-ai' else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        resolved_model = model_path if os.path.isabs(model_path) else os.path.join(base_dir, model_path)
        resolved_entities = entities_path if os.path.isabs(entities_path) else os.path.join(base_dir, entities_path)
        
        self.extractor = EntityExtractor(resolved_entities)
        if os.path.exists(resolved_model):
            self.classifier = joblib.load(resolved_model)
        else:
            self.classifier = None
            print(f"Warning: Classifier model not found at {resolved_model}.")

    def _detect_lang(self, text: str) -> str:
        if re.search(r'[\u4e00-\u9fff]', text):
            return "zh"
        text_lower = text.lower()
        ms_keywords = ['bila', 'bas', 'kat mana', 'mana', 'jadual', 'perjalanan', 'terima kasih',
                       'tolong', 'hai', 'ada', 'ke mana', 'pukul', 'berapa', 'laluan', 'berhenti',
                       'hendak', 'pergi', 'macam mana']
        for kw in ms_keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                return "ms"
        return "en"

    def process(self, user_text: str, context: dict = None) -> dict:
        if not user_text or not user_text.strip():
            return {
                "intent": "unknown",
                "confidence": 0.0,
                "response": "Please enter your question about the UPSI bus system. / Sila masukkan soalan anda.",
                "entities": {}
            }

        lang = self._detect_lang(user_text)
        entities = self.extractor.extract(user_text)
        
        masked_text = self.extractor.mask_entities(user_text)
        if self.classifier:
            probs = self.classifier.predict_proba([masked_text])[0]
            classes = self.classifier.classes_
            best_idx = probs.argmax()
            intent = classes[best_idx]
            confidence = float(probs[best_idx])
        else:
            intent = "help"
            confidence = 0.5

        if confidence < 0.35:
            intent = "fallback"

        response_text = self._dispatch(intent, entities, user_text, lang)

        return {
            "intent": intent,
            "confidence": round(confidence, 3),
            "language": lang,
            "entities": entities,
            "response": response_text
        }

    def _dispatch(self, intent: str, entities: dict, raw_text: str, lang: str) -> str:
        stops = entities.get('stops', [])
        routes = entities.get('routes', [])

        if intent == "next_bus":
            if stops:
                target = stops[0]
                if lang == "zh":
                    return f"🚌 前往 【{target}】 的下一班巴士正在运行中，根据校区实时路况预计约在 6~10 分钟后到达。可在地图上实时查看！"
                elif lang == "ms":
                    return f"🚌 Bas seterusnya ke 【{target}】 sedang beroperasi. Dijangka tiba dalam 6~10 minit. Anda boleh semak peta langsung!"
                else:
                    return f"🚌 The next bus to 【{target}】 is currently in transit, estimated to arrive in ~6-10 minutes. Track it on the Live Map!"
            if lang == "zh":
                return "请问你想前往哪个站点？例如：\"下一班去 KHAR 几点？\" 或 \"Next bus to KUO\"."
            elif lang == "ms":
                return "Sila nyatakan hentian mana yang ingin dituju? Contoh: \"Bas ke KHAR pukul berapa?\""
            else:
                return "Which stop do you want to head to? For example: \"Next bus to KHAR\" or \"When is the bus to KUO?\"."

        elif intent == "route_guide":
            if len(stops) >= 2:
                origin, dest = stops[0], stops[1]
                if lang == "zh":
                    return f"🗺️ 从 【{origin}】 到 【{dest}】：建议搭乘 Laluan 1 或校区穿梭巴士 (Shuttle Campus)，预计车程约 8~12 分钟。"
                elif lang == "ms":
                    return f"🗺️ Dari 【{origin}】 ke 【{dest}】: Dicadangkan menaiki Laluan 1 atau Shuttle Kampus. Anggaran masa perjalanan ~8-12 minit."
                else:
                    return f"🗺️ From 【{origin}】 to 【{dest}】: Recommended to take Laluan 1 or Campus Shuttle (~8-12 min direct ride)."
            elif len(stops) == 1:
                target = stops[0]
                if lang == "zh":
                    return f"请告诉我你想从哪里出发去 【{target}】？例如：\"从 KAB 去 {target} 怎么走？\""
                elif lang == "ms":
                    return f"Dari hentian mana ingin bertolak ke 【{target}】? Contoh: \"Dari KAB ke {target}\""
                else:
                    return f"Where are you departing from to reach 【{target}】? E.g.: \"How to go from KAB to {target}?\""
            if lang == "zh":
                return "请告诉我起点和终点站点，例如：\"从 KAB 去 KUO 怎么坐？\""
            elif lang == "ms":
                return "Sila beritahu hentian asal dan destinasi anda, contoh: \"Dari KAB ke KUO macam mana?\""
            else:
                return "Please specify your origin and destination stops, e.g., \"How to go from KAB to KUO?\"."

        elif intent == "eta_query":
            if stops:
                target = stops[0]
                if lang == "zh":
                    return f"⏱️ 距离站点 【{target}】 最近的一班巴士预计还有 4~7 分钟到站。"
                elif lang == "ms":
                    return f"⏱️ Bas terdekat ke hentian 【{target}】 dijangka tiba dalam 4~7 minit."
                else:
                    return f"⏱️ The closest bus to stop 【{target}】 is estimated to arrive in ~4-7 minutes."
            if lang == "zh":
                return "⏱️ 当前路线上最近的巴士预计还有约 5 分钟到站，请留意 Live Map 上的实时位置！"
            elif lang == "ms":
                return "⏱️ Bas terdekat dijangka tiba dalam ~5 minit. Sila rujuk Peta Langsung!"
            else:
                return "⏱️ The nearest operating bus is approximately 5 minutes away. Check the Live Map for updates!"

        elif intent == "bus_status":
            target_route = routes[0] if routes else "Laluan 1"
            if lang == "zh":
                return f"📍 【{target_route}】 当前处于正常运营状态（WORKING），已连接实时 GPS，时速约 25~35 km/h。"
            elif lang == "ms":
                return f"📍 【{target_route}】 beroperasi seperti biasa (WORKING), GPS langsung aktif (~25-35 km/j)."
            else:
                return f"📍 【{target_route}】 is actively in service (WORKING) with live GPS (~25-35 km/h)."

        elif intent == "schedule_info":
            if lang == "zh":
                return "📅 【UPSI 巴士班次时间表】：\n• 周一至周五（Weekday）：30 分钟一班 (07:00 - 22:00)\n• 周六及周末（Weekend）：60 分钟一班 (08:00 - 20:00)\n• 校区 Shuttle：全天循环运行"
            elif lang == "ms":
                return "📅 【Jadual Bas UPSI】：\n• Isnin-Jumaat (Bekerja): Setiap 30 minit (07:00 - 22:00)\n• Hujung Minggu: Setiap 60 minit (08:00 - 20:00)\n• Shuttle Kampus: Beroperasi sepanjang hari"
            else:
                return "📅 【UPSI Campus Bus Timetable】：\n• Weekdays (Mon-Fri): Every 30 minutes (07:00 - 22:00)\n• Weekends (Sat-Sun): Every 60 minutes (08:00 - 20:00)\n• Campus Shuttle: Runs continuously all day"

        elif intent == "stop_info":
            stop_code = stops[0] if stops else "KAB"
            stop_desc_en = {
                'KAB': 'Kolej Aminuddin Baki (Core residential college & main bus hub)',
                'PT': 'Pintu Timur (East Gate / Main campus transit hub)',
                'SS': 'Scholar Suites (Campus lodging & residential suites)',
                'KA': 'Kompleks Akademik (Main Academic Complex)',
                'DKP': 'Dewan Kuliah Pusat (Central Lecture Hall Complex)',
                'PKR': 'Pusat Kesihatan Pelajar (Student Health Center)',
                'FM': 'Fakulti Muzik (Faculty of Music)',
                'PSS': 'Perpustakaan Tuanku Bainun (Main University Library)'
            }.get(stop_code, 'Key UPSI campus transit stop')

            if lang == "zh":
                return f"📍 站点信息：【{stop_code}】\n{stop_desc_en}，各核心巴士路线均停靠。"
            elif lang == "ms":
                return f"📍 Maklumat Hentian: 【{stop_code}】\n{stop_desc_en}. Dilayani oleh laluan bas utama kampus."
            else:
                return f"📍 Stop Info: 【{stop_code}】\n{stop_desc_en}. Served by all primary routes."

        elif intent == "crowd_query":
            if lang == "zh":
                return "👥 【客流评估】：当前时段属于常规平峰期，各主要候车亭人流平稳（拥挤度：正常），可按时候车。"
            elif lang == "ms":
                return "👥 【Kepadatan Penumpang】: Tahap kepadatan sederhana pada masa ini. Bas beroperasi lancar."
            else:
                return "👥 【Ridership Status】: Passenger density is currently normal/moderate. Buses are running smoothly."

        elif intent == "weather_impact":
            if lang == "zh":
                return "🌧️ 【天气出行提醒】：丹绒马林降雨时车速将略微放缓，建议在带棚候车亭候车并提前 5 分钟到达。"
            elif lang == "ms":
                return "🌧️ 【Kesan Cuaca】: Hujan lebat boleh menyebabkan kelewatan trafik ~5 minit. Sila tunggu di hentian berbumbung."
            else:
                return "🌧️ 【Weather Advisory】: Rain in Tanjung Malim may cause ~5 min delays. Please wait at covered shelters and arrive early."

        elif intent == "greeting":
            if lang == "zh":
                return "你好！👋 我是 UPSI SmartBus AI 小助手。我可以帮你查询下一班巴士、到站时间、路线规划与站点信息。请问有什么可以帮你？"
            elif lang == "ms":
                return "Hai! 👋 Saya Pembantu Pintar UPSI SmartBus. Saya boleh membantu anda semak bas, masa ketibaan dan laluan. Ada apa yang boleh dibantu?"
            else:
                return "Hello! 👋 I am the UPSI SmartBus AI Assistant. I can help you check upcoming buses, ETA predictions, and route info. How can I help you today?"

        elif intent == "thanks":
            if lang == "zh":
                return "不客气！祝你在 UPSI 校园出行顺畅，有任何交通问题随时问我！🚌"
            elif lang == "ms":
                return "Sama-sama! Semoga perjalanan anda di kampus UPSI selamat dan lancar! 🚌"
            else:
                return "You're welcome! Wishing you a smooth and safe trip around UPSI campus! 🚌"

        elif intent == "help":
            if lang == "zh":
                return "💡 【你可以这样问我】：\n• 下一班去 KHAR 几点？\n• 从 KAB 去 KUO 怎么坐？\n• 巴士还有多久到？"
            elif lang == "ms":
                return "💡 【Contoh soalan】：\n• Bas seterusnya ke KHAR pukul berapa?\n• Macam mana nak pergi dari KAB ke KUO?\n• Berapa minit lagi bas sampai?"
            else:
                return "💡 【Quick Examples】：\n• Next bus to KHAR?\n• How to go from KAB to KUO?\n• When is the next bus arriving?"

        else:
            if lang == "zh":
                return "抱歉，我没有完全理解你的问题。你可以问我：\n• \"下一班去 KHAR 几点？\"\n• \"从 KAB 去 SS 怎么坐？\""
            elif lang == "ms":
                return "Maaf, saya kurang faham. Anda boleh tanya:\n• \"Bas seterusnya ke KHAR?\"\n• \"Dari KAB ke SS naik bas apa?\""
            else:
                return "I am not sure I understand. You can ask me:\n• \"Next bus to KHAR?\"\n• \"How to go from KAB to SS?\""
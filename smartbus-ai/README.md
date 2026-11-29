---
title: SmartBus UPSI AI
emoji: 🚌
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
---

# SmartBus UPSI AI Core

Backend AI microservice for UPSI SmartBus (XGBoost ETA prediction, Multilingual Neural + Live-Bus Chatbot, Smart Route Recommender, and Anomaly Detection).

## Endpoints
- `GET /api/health` — Health check
- `POST /api/predict_eta` — XGBoost + weather ETA prediction (`xgboost_eta_upsi.pkl`)
- `POST /api/chat` — Multilingual (EN/MS/ZH) neural & live-bus chatbot
- `POST /api/recommend_route` — Direct & transfer campus route finder
- `POST /api/anomaly_check` — Speed & route anomaly detector

## Optional Free Cloud LLM Fallback
In Hugging Face Space **Settings → Variables and secrets**, optionally add either:
- `GEMINI_API_KEY` (Google AI Studio free tier — `gemini-2.5-flash`)
- `GROQ_API_KEY` (Groq free tier — `llama-3.1-8b-instant`)

Route/ETA/live-bus queries are always answered deterministically by MiniLM + RouteRecommender (zero hallucination); open-ended questions fall back to the Cloud LLM if a key is set.

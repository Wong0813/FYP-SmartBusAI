# SmartBus UPSI — AI Backend Service

This repository contains the Python-based AI microservice for the **SmartBus UPSI** Final Year Project (FYP). It provides RESTful APIs consumed by the SmartBus Android application for bus arrival time prediction, campus route recommendation, multilingual chatbot assistance, and telemetry anomaly detection.

## Features

- **ETA Prediction**: Predicts bus Estimated Time of Arrival (ETA) using a fine-tuned XGBoost regression model (`xgboost_eta_upsi.pkl`) combined with live weather delay factors.
- **Multilingual AI Chatbot**: Supports English, Bahasa Melayu, and Chinese queries using Sentence-Transformers semantic matching (`all-MiniLM-L6-v2`) with optional cloud LLM fallback.
- **Route Recommendation**: Finds direct and transfer campus bus routes between UPSI stops.
- **Anomaly Detection**: Monitors bus telemetry (speed, off-route distance, and halt duration) to detect speeding or route deviations.

## Project Structure

```text
.
├── api/                  # Flask application and API route blueprints
│   ├── app.py
│   └── routes/
├── data/                 # Campus knowledge base and processed datasets
├── models/               # Trained XGBoost, anomaly, and embedding models
├── notebooks/            # Evaluation plots and training visualizations
├── src/                  # Core AI modules (predict, chatbox, routing)
├── Dockerfile            # Container configuration for Cloud Run deployment
├── requirements.txt      # Python dependencies
└── run_ai_server.bat     # Local Windows startup script
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check and available endpoints |
| `POST` | `/api/predict_eta` | Predict bus ETA in seconds and minutes |
| `POST` | `/api/chat` | Process student/user questions in the chatbox |
| `POST` | `/api/recommend_route` | Recommend direct or transfer bus routes |
| `POST` | `/api/anomaly_check` | Check bus telemetry for speeding or off-route anomalies |

## Getting Started (Local)

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Flask server**:
   ```bash
   python api/app.py
   ```
   The server starts on `http://localhost:5000` by default.

## Deployment (Google Cloud Run)

The service is containerized with `Dockerfile` and deployed on Google Cloud Run:

```bash
gcloud run deploy smartbus-upsi-ai --source . --region asia-southeast1 --allow-unauthenticated --memory 2Gi --cpu 1 --min-instances 0 --max-instances 2 --timeout 120
```

### Optional Environment Variables

For open-ended chatbot fallback, you may configure either key in your runtime environment:
- `GEMINI_API_KEY` — Google AI Studio (`gemini-2.5-flash`)
- `GROQ_API_KEY` — Groq (`llama-3.1-8b-instant`)

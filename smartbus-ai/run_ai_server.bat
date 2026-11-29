@echo off
title SmartBus UPSI AI Microservice Engine
echo ================================================================
echo    SMARTBUS UPSI - AI MICROSERVICE & ALGORITHM CONSOLE
echo    Endpoints: /api/predict_eta, /api/chat, /api/recommend_route
echo ================================================================
echo.
echo [*] Starting Python Flask Engine on port 5000...
python -X utf8 api\app.py
pause

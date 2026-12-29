@echo off
cd /d d:\mitau\cosmos_anomaly_engine
set PYTHONPATH=d:\mitau\cosmos_anomaly_engine
start "" http://127.0.0.1:8770
d:\mitau\exoplanet_hunter\.venv\Scripts\python.exe -m uvicorn cosmos_engine.webapp:app --host 127.0.0.1 --port 8770

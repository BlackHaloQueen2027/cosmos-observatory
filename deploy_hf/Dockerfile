FROM python:3.12-slim

WORKDIR /app

# Lightweight scientific + FastAPI + Kaggle API stack (fits effortlessly in HF Spaces 16 GB RAM)
COPY deploy_hf/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY cosmos_engine /app/cosmos_engine

# Hugging Face Spaces expects port 7860
ENV PYTHONPATH=/app
ENV PORT=7860

EXPOSE 7860

CMD ["uvicorn", "cosmos_engine.webapp:app", "--host", "0.0.0.0", "--port", "7860"]

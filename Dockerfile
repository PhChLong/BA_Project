# API image: Hugging Face Spaces (Docker) or any container host
FROM python:3.13-slim
WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY src/features.py src/features.py
COPY app app
COPY models models
COPY data/processed/clean.csv data/processed/clean.csv
ENV PREDICTION_LOG=/tmp/predictions.jsonl PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT}"]

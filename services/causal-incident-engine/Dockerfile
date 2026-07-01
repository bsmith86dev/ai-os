FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --default-timeout=60 --no-cache-dir -r requirements.txt

COPY models.py store.py classifier.py causal.py enricher.py explainer.py main.py ./

EXPOSE 9003

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9003"]

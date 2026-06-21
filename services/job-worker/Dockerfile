FROM python:3.12-slim

WORKDIR /app

# Install dependencies (with longer timeout for slow networks)
RUN pip install --default-timeout=60 --no-cache-dir nats-py requests

# Copy worker script
COPY worker.py .

CMD ["python", "worker.py"]

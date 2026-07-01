FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY core/ core/

ENV PYTHONUNBUFFERED=1

EXPOSE 9005

# Bind to 0.0.0.0 so k3s can reach it via the WSL2 host LAN IP (10.0.10.10).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9005"]

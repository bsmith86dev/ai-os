FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --default-timeout=60 --no-cache-dir -r requirements.txt

COPY db.py graph.py llm.py extractor.py main.py ./

EXPOSE 9002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9002"]

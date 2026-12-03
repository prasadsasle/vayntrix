FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data ./data
COPY models ./models
COPY results ./results
COPY scripts ./scripts
EXPOSE 8000
# The server reads $PORT (hosts like Render set it) and falls back to 8000.
CMD ["python", "-m", "app.server"]

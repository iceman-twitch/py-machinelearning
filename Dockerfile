# Quick ML - Iris classifier API
FROM python:3.10-slim

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source.
COPY src/ ./src/
COPY api/ ./api/

# Train at build time so the image ships with a ready-to-serve model.
RUN python -m src.train

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

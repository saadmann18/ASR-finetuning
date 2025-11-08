# Dockerfile for Whisper German ASR
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
COPY requirements-api.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application code
COPY src/ ./src/
COPY api/ ./api/
COPY demo/ ./demo/

# Copy model (if available locally)
# COPY whisper_test_tuned/ ./whisper_test_tuned/

# Expose ports
EXPOSE 8000 7860

# Default command (can be overridden)
CMD ["python", "api/main.py"]

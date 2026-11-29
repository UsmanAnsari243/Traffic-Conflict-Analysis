# Multi-stage / lightweight Python 3.11 container for Traffic Conflict Analysis
FROM python:3.11-slim

# Avoid prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install system dependencies for OpenCV, headless rendering, and SUMO
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency definition first for caching
COPY requirements.txt .

# Upgrade pip and install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code and assets
COPY . .

# Ensure dashboard data is exported
RUN python scripts/export_dashboard_data.py || true

# Expose port 8000 (Unified Web Studio & API)
EXPOSE 8000

# Container healthcheck hitting the unified server /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Default command: the unified API server (frontend + upload/analysis + /health)
CMD ["python", "src/traffic_conflict/server/api_server.py", "8000"]

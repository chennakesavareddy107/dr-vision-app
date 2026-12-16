# ── DR Vision — Dockerfile for Hugging Face Spaces ────────────────────────────
# Base: Python 3.11 slim (matches venv Python version closely; avoids heavy full image)
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# ── System dependencies ────────────────────────────────────────────────────────
# libgl1 + libglib2.0-0 required by OpenCV (cv2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Playwright Chromium + Linux OS dependencies ────────────────────────────────
# This installs Chromium and all required system libs (libnss3, libatk, etc.)
# inside the container — no system Chrome needed.
RUN playwright install --with-deps chromium

# ── Application files ──────────────────────────────────────────────────────────
COPY . .

# Ensure storage directory exists (analyses written here at runtime)
RUN mkdir -p storage/analyses

# ── Hugging Face Spaces runs containers as a non-root user; create a writable
#    home directory so Playwright can write its browser profile cache.
RUN useradd -m -u 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

# ── Port ───────────────────────────────────────────────────────────────────────
# Hugging Face Spaces expects the app on port 7860
EXPOSE 7860

# ── Start ─────────────────────────────────────────────────────────────────────
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860"]


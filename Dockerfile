# ==========================================
# Stage 1️⃣ Builder
# ==========================================
FROM registry.access.redhat.com/hi/python:3.12-builder AS builder
USER root
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .

# Create a virtual environment and install pip dependencies
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install -r requirements.txt && \
    /opt/venv/bin/pip uninstall -y opencv-python opencv-contrib-python && \
    /opt/venv/bin/pip install --force-reinstall opencv-python-headless

RUN mkdir -p /app/.deepface

# ==========================================
# Stage 2️⃣ Final (Rootless & Hardened)
# ==========================================
FROM registry.access.redhat.com/hi/python:3.12 AS final

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    # Tell DeepFace where to write model files so it doesn't fail on restricted host directories
    DEEPFACE_HOME="/app" 

USER root
WORKDIR /app

# Copy the venv and set ownership to rootless user (1001)
COPY --from=builder --chown=1001:0 /opt/venv /opt/venv

# Copy your application code and set ownership
COPY --chown=1001:0 . .

# Ensure the rootless user has a writable directory for downloading ML models
COPY --from=builder --chown=1001:0 /app/.deepface /app/.deepface

# Switch to the non-root user
USER 1001

VOLUME /app/.deepface

# Execute uvicorn explicitly from the venv binary path to bypass missing OS env utilities
CMD ["/opt/venv/bin/uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
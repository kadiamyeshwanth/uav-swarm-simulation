# ============================================================================
# Production Docker Image for UAV Swarm Simulation
#
# Multi-stage build for optimized image size
# GPU support with CUDA 11.8
# ============================================================================

FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04 as base

# ── Base Setup ─────────────────────────────────────────────────────────────

WORKDIR /workspace

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libyaml-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Python Setup ───────────────────────────────────────────────────────────

RUN python3 -m pip install --upgrade \
    pip \
    setuptools \
    wheel

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install -r requirements.txt && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# ── Application Setup ──────────────────────────────────────────────────────

COPY . .

# Create necessary directories
RUN mkdir -p logs checkpoints results/rescue_packages

# Set permissions
RUN chmod +x run_production.py setup_production.py deploy.sh

# Download models
RUN python3 setup_production.py

# ── Runtime Configuration ──────────────────────────────────────────────────

EXPOSE 5000 6006 41451

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python3 -c "import torch; print('Health check passed')" || exit 1

# Default command
CMD ["python3", "run_production.py", "--backend", "airsim", "--mode", "train", "--episodes", "50"]

# ── Multi-stage: Slim production image ────────────────────────────────────

FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04 as production

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1

# Copy minimal dependencies from builder
COPY --from=base /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=base /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu
COPY --from=base /workspace /workspace

# Runtime dependencies only
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

EXPOSE 5000 6006 41451

CMD ["python3", "run_production.py"]

# ============================================================================
# BUILD & DEPLOY
# ============================================================================
#
# Build:
#   docker build -t uav-swarm:latest -f Dockerfile .
#   docker build --target slim -t uav-swarm:slim .
#
# Run (GPU):
#   docker run --rm --gpus all -v $(pwd)/logs:/workspace/logs uav-swarm:latest
#
# Run (CPU + Port Forward):
#   docker run --rm -p 5000:5000 -p 6006:6006 uav-swarm:latest
#
# Push to Registry:
#   docker tag uav-swarm:latest myregistry/uav-swarm:latest
#   docker push myregistry/uav-swarm:latest
#
# ============================================================================

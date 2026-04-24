#!/bin/bash
# ============================================================================
# Production Deployment Script for UAV Swarm Simulation
#
# Deploys to cloud (e.g., AWS EC2, Azure VMs) or edge devices
# Supports: Linux, Docker, Kubernetes
# ============================================================================

set -e

DEPLOYMENT_ENV=${1:-"local"}  # local, docker, aws, azure, edge
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================================="
echo "UAV SWARM SIMULATION - PRODUCTION DEPLOYMENT"
echo "=============================================================="
echo "Environment: $DEPLOYMENT_ENV"
echo "Project: $PROJECT_DIR"
echo "=============================================================="

# ── Common Setup ───────────────────────────────────────────────────

echo "[1/5] Installing dependencies..."
cd "$PROJECT_DIR"
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

echo "[2/5] Setting up production environment..."
mkdir -p logs checkpoints results/rescue_packages

echo "[3/5] Verifying models..."
python3 setup_production.py

# ── Environment-Specific Deployment ────────────────────────────────

case $DEPLOYMENT_ENV in

    local)
        echo "[4/5] Starting AirSim simulation..."
        echo "  → AirSim must be running on localhost:41451"
        echo "  → Launch with: ./Blocks.sh -windowed"
        
        echo "[5/5] Starting production simulation..."
        python3 run_production.py \
            --backend airsim \
            --mode train \
            --episodes 50 \
            --log-level INFO
        ;;

    docker)
        echo "[4/5] Building Docker image..."
        docker build -t uav-swarm:latest \
            -f Dockerfile \
            --build-arg EXTRA_PIP_INSTALL="torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118" \
            .
        
        echo "[5/5] Running container..."
        docker run --rm \
            --gpus all \
            -v "$(pwd)/logs:/workspace/logs" \
            -v "$(pwd)/checkpoints:/workspace/checkpoints" \
            -p 6006:6006 \
            uav-swarm:latest \
            python3 run_production.py \
            --backend airsim \
            --mode train \
            --episodes 50
        ;;

    aws)
        echo "[4/5] Deploying to AWS EC2..."
        INSTANCE_ID=${2:-"i-1234567890abcdef0"}
        
        # Copy to EC2
        scp -r "$PROJECT_DIR" ec2-user@"$INSTANCE_ID":/home/ec2-user/
        
        # SSH and run
        ssh ec2-user@"$INSTANCE_ID" << 'EOF'
            cd ~/uav_swarm_simulation
            chmod +x deploy.sh
            ./deploy.sh local
        EOF
        ;;

    azure)
        echo "[4/5] Deploying to Azure Container Instances..."
        az container create \
            --resource-group uav-swarm-rg \
            --name uav-swarm-instance \
            --image uav-swarm:latest \
            --cpu 4 --memory 16 \
            --gpu 1 \
            --environment-variables BACKEND=airsim
        ;;

    edge)
        echo "[4/5] Deploying to edge device (Jetson/RPi)..."
        echo "  → Target: NVIDIA Jetson or Raspberry Pi"
        echo "  → Compiling for ARM architecture..."
        
        # Cross-compile PyTorch for ARM (Jetson)
        pip3 install --no-deps \
            torch-2.0.0-cp39-cp39-manylinux2014_aarch64.whl
        
        echo "[5/5] Running on edge device..."
        python3 run_production.py \
            --backend pixhawk \
            --mode inference \
            --steps 1000 \
            --log-level DEBUG
        ;;

    *)
        echo "Unknown deployment environment: $DEPLOYMENT_ENV"
        echo "Options: local, docker, aws, azure, edge"
        exit 1
        ;;

esac

echo ""
echo "=============================================================="
echo "✅ DEPLOYMENT COMPLETE!"
echo "=============================================================="
echo ""
echo "Monitor progress:"
echo "  tensorboard --logdir=logs/ --port=6006"
echo ""
echo "View dashboards:"
echo "  http://localhost:5000  (Telemetry)"
echo "  http://localhost:6006  (TensorBoard)"
echo ""

# Quick Reference Guide

**For**: Developers, DevOps, Operators  
**Last Updated**: 2026-04-06

---

## 🚀 Quick Start (5 Minutes)

### Install
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 setup_production.py
```

### Run
```bash
# Terminal 1: Simulator
./Blocks/Blocks.exe -windowed

# Terminal 2: Training
python3 run_production.py --backend airsim --episodes 10

# Terminal 3: Monitor
tensorboard --logdir=logs/
```

### Access
- 🎯 **Dashboard**: http://localhost:5000
- 📊 **TensorBoard**: http://localhost:6006

---

## ⚙️ Configuration Quick Reference

### Change Backend
```bash
# Simulate (default)
sed -i 's/backend: .*/backend: airsim/' config/hardware.yaml

# Real hardware
sed -i 's/backend: .*/backend: pixhawk/' config/hardware.yaml
```

### Use Different YOLO
```bash
# Fastest (RPi/Jetson)
sed -i 's/yolo_model: .*/yolo_model: yolov8n/' config/models.yaml

# Balanced (laptop)
sed -i 's/yolo_model: .*/yolo_model: yolov8s/' config/models.yaml

# Most accurate (GPU)
sed -i 's/yolo_model: .*/yolo_model: yolov3/' config/models.yaml
```

### Adjust Performance
```bash
# More training workers (for better parallelism)
sed -i 's/num_workers: 4/num_workers: 16/' config/training.yaml

# Use GPU (if available)
sed -i 's/yolo_device: cpu/yolo_device: cuda:0/' config/models.yaml

# Enable FP16 (2x speedup)
sed -i 's/yolo_use_fp16: false/yolo_use_fp16: true/' config/models.yaml
```

---

## 🐳 Deployment Commands

### Local
```bash
python3 run_production.py --backend airsim --mode train --episodes 50
```

### Docker
```bash
docker build -t uav:latest .
docker run --gpus all -v $(pwd)/logs:/workspace/logs uav:latest
```

### Docker-Compose (Full Stack)
```bash
docker-compose up -d                    # Start
docker-compose logs -f simulation       # Monitor
docker-compose down                     # Stop
```

### Kubernetes
```bash
kubectl apply -f kubernetes/            # Deploy
kubectl logs -f deployment/uav-swarm    # Monitor
kubectl delete -f kubernetes/           # Cleanup
```

### AWS EC2
```bash
./deploy.sh aws i-1234567890abcdef0
```

### Azure
```bash
./deploy.sh azure --resource-group rg-uav
```

### Jetson/RPi (Edge)
```bash
./deploy.sh edge
```

---

## 📊 Monitoring

### View Logs
```bash
# Main log
tail -f logs/uav_swarm_simulation.log

# Hardware events
tail -f logs/hardware.log

# Performance metrics
tail -f logs/models.perf | jq .

# All errors
grep ERROR logs/*.log
```

### TensorBoard
```bash
tensorboard --logdir=logs/ --port 6006
# Open: http://localhost:6006
```

### System Stats
```bash
# GPU usage
nvidia-smi -l 1  # refresh every 1 second

# Docker stats
docker stats --no-stream

# Kubernetes
kubectl top pods
```

---

## 🔧 Troubleshooting

### YOLO Not Loading
```bash
# Reinstall
pip install --upgrade ultralytics

# Verify
python3 -c "from ultralytics import YOLO; print('OK')"

# Debug
python3 run_production.py --log-level DEBUG
```

### Out of Memory
```bash
# Use smaller model
sed -i 's/yolo_model: yolov3/yolo_model: yolov8n/' config/models.yaml

# Reduce batch size
sed -i 's/sgd_minibatch_size: 256/sgd_minibatch_size: 128/' config/training.yaml

# Check memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1
```

### AirSim Not Connecting
```bash
# Make sure simulator is running
lsof -i :41451  # Check port

# Restart simulator
pkill -f "Blocks.exe"
./Blocks/Blocks.exe -windowed

# Check config
cat config/hardware.yaml | grep ip
```

### Pixhawk Connection Timeout
```bash
# Verify MAVLink
mavproxy.py --master=udp:192.168.1.100:14550 --console

# Check network
ping 192.168.1.100

# Increase timeout
sed -i 's/timeout: 5/timeout: 10/' config/hardware.yaml
```

### GPU Out of VRAM
```bash
# Monitor in real-time
watch 'nvidia-smi | grep python'

# Use mixed precision (FP16)
python3 run_production.py --log-level INFO
# Then check logs for FP16 status

# Or force CPU
python3 run_production.py --backend airsim --log-level DEBUG
```

---

## 📦 Model Management

### List Models
```bash
python3 -c "
from models.yolo_real import ModelManager
mm = ModelManager('checkpoints')
for model_type in ['yolov3', 'yolov8n', 'yolov8s']:
    print(f'{model_type}: {mm.list_models(model_type)}')
"
```

### Register New Model
```bash
python3 -c "
from models.yolo_real import ModelManager
mm = ModelManager('checkpoints')
mm.register_model(
    model_type='yolov8s',
    version='1.1.0',
    file_path='yolov8s.pt',
    description='Faster variant',
    metrics={'fps': 67, 'mAP': 0.67}
)
"
```

### Export Model Card
```bash
python3 -c "
from models.yolo_real import ModelManager
mm = ModelManager('checkpoints')
mm.export_model_card('yolov3', '1.0.0', 'model_card.md')
"
cat model_card.md
```

---

## 📁 File Structure

```
Config Files (Edit These)
├── config/environment.yaml     → Simulation parameters
├── config/hardware.yaml        → Backend selection (airsim/pixhawk)
├── config/models.yaml          → AI model selection
├── config/audio.yaml           → Audio pipeline params
└── config/training.yaml        → PPO hyperparameters

Logging Output (Monitor These)
├── logs/uav_swarm_simulation.log      → Main events
├── logs/hardware.log                  → Device operations
├── logs/models.perf                   → Inference metrics
└── logs/training.perf                 → Training metrics

Checkpoints (Backup These)
├── checkpoints/best_model.pth         → Best training run
├── checkpoints/mha_ppo_ep_*.pth       → Per-episode snapshots
└── checkpoints/models.json            → Model registry

Results (Analyze These)
├── results/training_metrics.csv       → Training curves
├── results/rescue_packages/           → Mission evidence
│   ├── GPS coordinates
│   ├── Images (JPEG)
│   └── Audio (WAV)
└── results/metrics_logger.py          → Metrics utilities
```

---

## 🎯 Common Tasks

### Switch to Real Hardware
```bash
# 1. Update config
sed -i 's/backend: airsim/backend: pixhawk/' config/hardware.yaml
sed -i 's/ip: 127.0.0.1/ip: 192.168.1.100/' config/hardware.yaml

# 2. Deploy to Jetson
./deploy.sh edge

# 3. Verify connection
mavproxy.py --master=udp:192.168.1.100:14550 --console

# 4. Run
python3 run_production.py --backend pixhawk --mode inference
```

### Benchmark YOLOv3
```bash
python3 -c "
from models.yolo_real import YOLOv3Real
import numpy as np

yolo = YOLOv3Real(device='cuda:0')
image = np.random.randint(0, 255, (1280, 720, 3), dtype=np.uint8)

for i in range(100):
    yolo.detect(image)

stats = yolo.get_inference_stats()
print(f'FPS: {stats[\"fps\"]:.1f} | Mean: {stats[\"mean_ms\"]:.1f}ms | P99: {stats[\"p99_ms\"]:.1f}ms')
"
```

### Clear Cache
```bash
# Remove logs (keep last 30 days)
find logs -mtime +30 -delete

# Clear model cache
rm -rf ~/.cache/pip ~/.cache/ultralytics

# Clean Docker
docker system prune -a --volumes
```

### Backup Everything
```bash
tar czf backup_$(date +%Y%m%d_%H%M%S).tar.gz \
    config/ checkpoints/ results/ logs/
```

### Restore from Backup
```bash
tar xzf backup_*.tar.gz
```

---

## 🔐 Security Tips

### API Keys & Credentials
```bash
# Store in environment variables (NOT in git)
export PIXHAWK_IP=192.168.1.100
export PIXHAWK_TIMEOUT=10

# In Python
import os
pixhawk_ip = os.getenv("PIXHAWK_IP")
```

### Model Validation
```bash
# Verify checksum before using
python3 -c "
from models.yolo_real import ModelManager
mm = ModelManager('checkpoints')
path = mm.get_model('yolov3', '1.0.0')  # Auto-validates SHA256
"
```

### Secure Deployment
```bash
# Add secret to Kubernetes
kubectl create secret generic models \
    --from-file=checkpoints/best_model.pth

# Use in deployment (see kubernetes/deployment.yaml)
```

---

## 📈 Performance Tuning

### CPU-Only (Laptop)
```yaml
# config/models.yaml
yolo_model: yolov8n          # Smallest model
yolo_device: cpu             # CPU mode
yolo_use_fp16: false         # FP16 not available

# config/training.yaml
num_workers: 2               # Reduce parallelism
sgd_minibatch_size: 64       # Small batches
```

### GPU (Desktop)
```yaml
# config/models.yaml
yolo_model: yolov8s or yolov3    # Medium/large
yolo_device: cuda:0              # GPU acceleration
yolo_use_fp16: true              # Mixed precision

# config/training.yaml
num_workers: 16              # High parallelism
sgd_minibatch_size: 256      # Large batches
```

### Edge Device (Jetson Xavier)
```yaml
# config/models.yaml
yolo_model: yolov8n          # Smallest
yolo_device: cuda:0          # Use GPU
yolo_use_fp16: true          # FP16 speedup

# config/training.yaml
num_workers: 4               # Xavier has 8 cores, use 4
sgd_minibatch_size: 128
```

---

## 🧪 Testing

### Run All Tests
```bash
python3 -m pytest tests/test_production.py -v
```

### Run Specific Test
```bash
python3 -m pytest tests/test_production.py::TestHardwareAbstraction -v
```

### Test Coverage
```bash
python3 -m pytest tests/ --cov=. --cov-report=html
# Open: htmlcov/index.html
```

### Manual Verification
```bash
# Config manager
python3 -c "from config.config_manager import ConfigManager; c=ConfigManager(); print('✅ Config OK')"

# Hardware backend
python3 -c "from hardware.airsim_backend import AirSimBackend; print('✅ AirSim OK')"

# YOLO model
python3 -c "from models.yolo_real import YOLOv3Real; y=YOLOv3Real(); print(f'✅ YOLO OK (loaded={y.is_loaded})')"

# Logging
python3 -c "from logging_config import setup_logging; logger=setup_logging(__name__); logger.info('✅ Logging OK')"
```

---

## 📞 Support

### Debug Mode
```bash
# Enable debug logging
python3 run_production.py --log-level DEBUG

# Check logs
tail -100 logs/uav_swarm_simulation.log
```

### Check Versions
```bash
python3 -c "
import torch
import ray
import numpy as np
from ultralytics import YOLO

print(f'PyTorch: {torch.__version__}')
print(f'Ray: {ray.__version__}')
print(f'NumPy: {np.__version__}')
print(f'YOLO: {YOLO(\"yolov3\").model.model_name}')
"
```

### Report Issues
```bash
# Gather system info
python3 -c "
import platform
import torch

print('System Info:')
print(f'  OS: {platform.system()}')
print(f'  Python: {platform.python_version()}')
print(f'  PyTorch: {torch.__version__}')
print(f'  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')
" > system_info.txt

# Attach to issue
# Include: system_info.txt, logs/uav_swarm_simulation.log, config/*.yaml
```

---

## 🚀 Advanced

### Run Distributed Training
```bash
# Modify training config
sed -i 's/num_workers: 4/num_workers: 32/' config/training.yaml
sed -i 's/num_gpus: 1.0/num_gpus: 4.0/' config/training.yaml

python3 run_production.py --backend airsim --mode train
```

### Deploy Multi-Region
```bash
# AWS
./deploy.sh aws us-west-2 i-12345  # Oregon
./deploy.sh aws eu-west-1 i-67890  # Ireland

# Azure
./deploy.sh azure westus2 rg-west
./deploy.sh azure northeurope rg-eu
```

### Custom Model Integration
```python
# Add to models/yolo_real.py
class CustomYOLO(YOLOv3Real):
    def __init__(self, device='cpu'):
        super().__init__(device)
        self.custom_param = 42
    
    def detect(self, image):
        # Your custom logic
        return super().detect(image)
```

---

**Need Help?**
- 📖 [README_PRODUCTION.md](README_PRODUCTION.md) — Full guide
- 📋 [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md) — Verification
- 🔍 [PRODUCTION_DEPLOYMENT.md](PRODUCTION_DEPLOYMENT.md) — Detailed docs
- ✅ [PRODUCTION_IMPLEMENTATION_SUMMARY.md](PRODUCTION_IMPLEMENTATION_SUMMARY.md) — What's new

**Ready to Deploy?** → `./deploy.sh local`

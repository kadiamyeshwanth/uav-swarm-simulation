# Production Deployment Checklist

## Pre-Deployment Verification

### Code Quality
- [ ] All tests pass: `python3 -m pytest tests/`
- [ ] No linting errors: `pylint models/ hardware/ config/ logging_config.py`
- [ ] Type checking passes: `mypy --ignore-missing-imports .`
- [ ] Code coverage > 80%: `pytest --cov=. --cov-report=html`

### Dependencies
- [ ] Production requirements installed: `pip install -r requirements.txt`
- [ ] YOLO models downloaded: `python3 setup_production.py`
- [ ] GPU drivers installed (if applicable): `nvidia-smi`
- [ ] CUDA 11.8+ available (if GPU deployment): `python3 -c "import torch; print(torch.cuda.is_available())"`

### Configuration
- [ ] `config/hardware.yaml` updated for target backend (airsim/pixhawk)
- [ ] `config/models.yaml` specifies correct YOLO version
- [ ] `config/training.yaml` hyperparameters reviewed
- [ ] `config/environment.yaml` matches deployment environment
- [ ] All configs saved: `python3 -c "from config.config_manager import ConfigManager; c=ConfigManager(); c.save_config()"`

### Hardware
- [ ] AirSim simulator running (if backend=airsim)
  ```bash
  # Linux
  ./Blocks.sh -windowed
  
  # Windows
  Blocks.exe -windowed
  ```
- [ ] Pixhawk connected via MAVLink (if backend=pixhawk)
  ```bash
  # Verify with QGroundControl or
  mavproxy.py --master=udp:192.168.1.100:14550 --console
  ```
- [ ] Microphone array connected (if real hardware)
- [ ] Gimballed camera connected and calibrated
- [ ] Network connectivity verified

### Monitoring Infrastructure
- [ ] TensorBoard environment ready (port 6006 available)
- [ ] Dashboard server configured (port 5000 available)
- [ ] Logging directory writable: `mkdir -p logs && touch logs/test.log`
- [ ] Model checkpoint directory writable: `mkdir -p checkpoints && touch checkpoints/test.pth`

---

## Deployment Steps

### Local Deployment (AirSim)

1. **Verify prerequisites**
   ```bash
   python3 -c "from hardware.airsim_backend import AirSimBackend; print('✅ Backend ready')"
   python3 -c "from models.yolo_real import YOLOv3Real; y=YOLOv3Real(); print(f'YOLO: {y.is_loaded}')"
   ```

2. **Start AirSim simulator**
   ```bash
   ./Blocks/Blocks.exe -windowed  # Windows
   ./Blocks.sh -windowed          # Linux
   ```

3. **Launch training**
   ```bash
   python3 run_production.py \
       --backend airsim \
       --mode train \
       --episodes 50 \
       --log-level INFO
   ```

4. **Monitor in separate terminals**
   ```bash
   # Terminal A: TensorBoard
   tensorboard --logdir=logs/ --port=6006
   # Open: http://localhost:6006
   
   # Terminal B: Dashboard
   cd dashboard && python3 server.py
   # Open: http://localhost:5000
   
   # Terminal C: Logs
   tail -f logs/uav_swarm_simulation.log
   ```

5. **Verify success**
   - [ ] Training loss decreasing in TensorBoard
   - [ ] Episodes completing without errors
   - [ ] Mission logs appearing in rescue_packages/
   - [ ] GPU utilization stable (if GPU backend)

### Docker Deployment

1. **Build image**
   ```bash
   docker build -t uav-swarm:latest .
   ```

2. **Run container**
   ```bash
   docker run --rm \
       --gpus all \
       -v $(pwd)/logs:/workspace/logs \
       -v $(pwd)/checkpoints:/workspace/checkpoints \
       -p 5000:5000 -p 6006:6006 \
       uav-swarm:latest
   ```

3. **Access services**
   - Dashboard: http://localhost:5000
   - TensorBoard: http://localhost:6006

4. **Monitor logs**
   ```bash
   docker logs -f <container-id>
   ```

### Docker-Compose Deployment

1. **Start stack**
   ```bash
   docker-compose up -d
   ```

2. **Monitor**
   ```bash
   docker-compose logs -f simulation
   ```

3. **Access dashboards**
   - Dashboard: http://localhost:5000
   - TensorBoard: http://localhost:6006

4. **Stop stack**
   ```bash
   docker-compose down
   ```

### Kubernetes Deployment

1. **Prerequisites**
   ```bash
   # Ensure cluster access
   kubectl cluster-info
   
   # Create namespace
   kubectl create namespace uav-swarm
   ```

2. **Create secrets (if using private registry)**
   ```bash
   kubectl create secret docker-registry docker-secret \
     --docker-server=myregistry.azurecr.io \
     --docker-username=<username> \
     --docker-password=<password> \
     -n uav-swarm
   ```

3. **Apply configs**
   ```bash
   kubectl apply -f kubernetes/configmap.yaml
   ```

4. **Deploy**
   ```bash
   kubectl apply -f kubernetes/deployment.yaml
   ```

5. **Verify deployment**
   ```bash
   kubectl get pods -n uav-swarm
   kubectl logs -f deployment/uav-swarm-prod -n uav-swarm
   ```

6. **Port-forward for local access**
   ```bash
   # Dashboard
   kubectl port-forward svc/uav-swarm-service 5000:5000 -n uav-swarm
   
   # TensorBoard
   kubectl port-forward pods/<pod-name> 6006:6006 -n uav-swarm
   ```

### Real Hardware (Pixhawk) Deployment

1. **Flash Pixhawk firmware**
   ```bash
   # Use QGroundControl
   # Download latest stable: https://docs.px4.io/
   ```

2. **Configure Pixhawk**
   ```bash
   # Use QGroundControl for:
   # - Compass calibration
   # - Radio calibration
   # - ESC calibration
   # - LiPo battery settings
   # - Geofence setup
   ```

3. **Setup onboard compute**
   ```bash
   # SSH to Jetson/RPi
   ssh nx_user@jetson-ip
   
   # Deploy
   cd ~/uav_swarm_simulation
   ./deploy.sh edge
   ```

4. **Establish MAVLink connection**
   ```bash
   # From ground station
   mavproxy.py --master=/dev/ttyUSB0:921600 --console
   # Or UDP:
   mavproxy.py --master=udp:Ground_IP:14550 --console
   ```

5. **Run deployment**
   ```bash
   python3 run_production.py \
       --backend pixhawk \
       --mode inference \
       --steps 1000
   ```

6. **Monitor**
   ```bash
   # Check telemetry
   tail -f logs/hardware.log
   
   # Use QGroundControl for flight monitor
   ```

---

## Post-Deployment Validation

### Performance Checks
- [ ] YOLOv3 inference latency < 50ms (CPU) or < 15ms (GPU)
- [ ] GNN policy latency < 10ms
- [ ] Total perception latency < 100ms
- [ ] Training throughput > 500 samples/sec

### Functional Checks
- [ ] Audio detection triggers on survivor "scream" (simulated)
- [ ] Gimbal rotates to MUSIC DoA azimuth
- [ ] Visual confirmation retrieves person with >85% confidence
- [ ] Rescue package saved with all components (GPS, image, audio)
- [ ] Swarm re-routes 2 nearest neighbors on rescue alert
- [ ] Battery delegation works (low-battery drone hovers, healthy takes over)
- [ ] Coverage map updates correctly

### Safety Checks
- [ ] Geofence enforced (real hardware)
- [ ] RTH (Return-to-Home) activates on comms loss
- [ ] Watchdog timer prevents indefinite hovering
- [ ] Emergency land command executes
- [ ] No UAV collisions

### Data Integrity
- [ ] Mission logs complete with all fields
- [ ] Images save with correct EXIF metadata
- [ ] Audio snippets properly compressed
- [ ] Model checkpoints restore without corruption
- [ ] Config changes properly persisted

---

## Rollback Plan

### If Deployment Fails

1. **Check logs**
   ```bash
   grep -r "ERROR" logs/
   tail -100 logs/uav_swarm_simulation.log
   ```

2. **Verify connectivity**
   ```bash
   # AirSim
   python3 -c "from hardware.airsim_backend import AirSimBackend; b=AirSimBackend([], {}); print(b.connect())"
   
   # Pixhawk
   mavproxy.py --master=udp:192.168.1.100:14550 --console
   ```

3. **Revert config**
   ```bash
   git checkout config/
   ```

4. **Restart services**
   ```bash
   # Docker
   docker restart <container-id>
   
   # Kubernetes
   kubectl rollout undo deployment/uav-swarm-prod -n uav-swarm
   ```

5. **Restore from backup**
   ```bash
   tar xzf backup_models.tar.gz
   ```

---

## Performance Benchmarking

### Benchmark YOLOv3
```bash
python3 -c "
from models.yolo_real import YOLOv3Real
import numpy as np

yolo = YOLOv3Real(device='cuda:0')
image = np.random.randint(0, 255, (1280, 720, 3), dtype=np.uint8)

for i in range(100):
    detected, conf, boxes = yolo.detect(image)

stats = yolo.get_inference_stats()
print(f'FPS: {stats[\"fps\"]:.1f}')
print(f'Mean latency: {stats[\"mean_ms\"]:.1f}ms')
print(f'P99 latency: {stats[\"p99_ms\"]:.1f}ms')
"
```

### Benchmark GNN Policy
```bash
python3 -c "
from models.gnn_policy import GNNPolicyNetwork
import torch
import time

policy = GNNPolicyNetwork(obs_dim=24, action_dim=3)
obs = torch.randn(64, 24)

times = []
for _ in range(100):
    t0 = time.time()
    _ = policy(obs)
    times.append(time.time() - t0)

import numpy as np
times = np.array(times)
print(f'Mean: {np.mean(times)*1000:.2f}ms')
print(f'P99: {np.percentile(times, 99)*1000:.2f}ms')
"
```

---

## Monitoring & Alerts

### Key Metrics to Monitor
- GPU utilization (should be > 80% during training)
- GPU memory (should be < 90% of capacity)
- Training loss (should be decreasing)
- Inference latency (should be stable)
- Episode reward (should be increasing)
- Model accuracy (should improve over episodes)

### Alert Thresholds
- [ ] GPU temp > 85°C → reduce batch size
- [ ] GPU memory > 95% → OOM imminent
- [ ] Inference latency spike > 2x mean → investigate bottleneck
- [ ] Episode stuck for > 5min → restart
- [ ] Model loss NaN/Inf → check data pipeline

---

## Maintenance Schedule

| Task | Frequency | Command |
|------|-----------|---------|
| Update models | Weekly | `python3 setup_production.py` |
| Backup checkpoints | Daily | `tar czf backup_$(date +%s).tar.gz checkpoints/` |
| Clean logs | Monthly | `find logs -mtime +30 -delete` |
| Security updates | Monthly | `pip install --upgrade -r requirements.txt` |
| Model retraining | Quarterly | `python3 run_production.py --episodes 100` |
| Hardware calibration | As needed | Use QGroundControl |

---

## Escalation Contacts

| Severity | Issue | Contact | SLA |
|----------|-------|---------|-----|
| P1 | System down | DevOps | 15min |
| P2 | Performance degradation | ML Engineer | 1hr |
| P3 | Configuration issue | Site Reliability | 4hr |
| P4 | Minor bug | Developer | 24hr |

---

## Sign-Off

- [ ] **Deployment Engineer**: _________________ Date: _____
- [ ] **Technical Lead**: _________________ Date: _____
- [ ] **Operations Manager**: _________________ Date: _____

---

**Last Updated**: 2026-04-06  
**Version**: 1.0.0  
**Status**: ✅ Ready for Production Deployment

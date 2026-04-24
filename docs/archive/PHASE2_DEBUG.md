
# Phase 2: Testing & Debugging Guide

## Quick Diagnostics

### Test 1: Check GNN Model Initialization

```python
# test_gnn_init.py
import torch
from models.gnn_policy import GNNPolicyNetwork

# Should initialize without errors
model = GNNPolicyNetwork(obs_dim=20, action_dim=4)
print("✓ GNN model initialized")

# Test forward pass
x = torch.randn(8, 20)  # Batch of 8 observations
logits, values = model(x)
print(f"✓ Forward pass: logits {logits.shape}, values {values.shape}")

# Test gradient flow
loss = logits.mean() + values.mean()
loss.backward()
print("✓ Gradient flow works")
```

**Run:** `python test_gnn_init.py`

---

### Test 2: Check RLlib ModelV2 Integration

```python
# test_rllib_modelv2.py
import torch
import gymnasium as gym
from models.rllib_gnn import GNNModelV2

# Create model
obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(20,), dtype='float32')
action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype='float32')

model = GNNModelV2(
    obs_space=obs_space,
    action_space=action_space,
    num_outputs=4,
    model_config={},
    name="test",
)

# Forward pass
x = torch.randn(2, 20)
out, _ = model({"obs": x}, state=[], seq_lens=None)
value = model.value_function()

print(f"✓ ModelV2.forward: {out.shape}")
print(f"✓ ModelV2.value_function: {value.shape}")
```

**Run:** `python test_rllib_modelv2.py`

---

### Test 3: Environment Integration

```python
# test_env_integration.py
from envs.disaster_env import DisasterEnv

try:
    env = DisasterEnv()
    obs_dict, info = env.reset()
    
    print(f"✓ Env reset successful")
    print(f"  Agents: {list(obs_dict.keys())}")
    print(f"  Obs shapes: {[(k, v.shape) for k, v in obs_dict.items()]}")
    
    # One step
    actions = {agent_id: env.action_space.sample() for agent_id in obs_dict.keys()}
    obs, rewards, dones, truncs, info = env.step(actions)
    print(f"✓ Env step successful")
    print(f"  Rewards: {rewards}")
    
    env.close()
except Exception as e:
    print(f"✗ Environment error: {e}")
    print("  → AirSim may not be running")
```

**Run:** `python test_env_integration.py`

---

## Common Issues During Training

### Issue 1: "RuntimeError: grad_fn has already been released"

**Cause:** Training on detached tensors.

**Fix in `training/train.py`:**
```python
# WRONG:
obs = obs.detach()  # Don't detach!
action_logits, values = model(obs)  # Can't backprop

# CORRECT:
action_logits, values = model(obs)  # Keep gradients
```

---

### Issue 2: "nan" values in loss

**Cause:** Learning rate too high or gradient explosion.

**Debug:**
```python
# Add to training loop
for param in model.parameters():
    if torch.isnan(param.grad).any():
print(f"❌ NaN gradient detected in {param.name}")
```

**Fix:**
```python
# In rllib_config.py:
"lr": 1e-4,  # Reduce learning rate
"grad_clip": 0.3,  # Tighter gradient clipping
```

---

### Issue 3: Reward stuck at constant value

**Cause:Model not learning, policy degenerate.

**Check:**
```python
# 1. Verify loss is decreasing
python -c "
import json
with open('results/training_metrics.json') as f:
    data = json.load(f)
    losses = [m['policy_loss'] for m in data[-50:]]
    print(f'Recent losses: {losses[-5:]}')
    print(f'Trend: {\"Decreasing\" if losses[-1] < losses[0] else \"Increasing\"}')
"

# 2. Check policy diversity (entropy)
python -c "
import json
with open('results/training_metrics.json') as f:
    data = json.load(f)
    entropies = [m.get('entropy', 0) for m in data[-50:]]
    print(f'Recent entropy: {entropies[-5:]}')
    if max(entropies) < 0.1:
        print('⚠️  Policy is too deterministic!')
"
```

**Fix:**
```python
# Increase entropy regularization
"entropy_coeff": 0.05,  # was 0.01

# Or reduce clip_param for more exploration
"clip_param": 0.1,  # was 0.2
```

---

### Issue 4: Out of Memory (OOM)

**Symptoms:** Training crashes with CUDA OOM error.

**Fix (in order of impact):**

```python
# 1. Reduce rollout workers
"num_rollout_workers": 2,  # was 4

# 2. Reduce envs per worker
"num_envs_per_worker": 1,  # was 2

# 3. Reduce batch sizes
"train_batch_size": 2048,  # was 4096
"sgd_minibatch_size": 64,  # was 128

# 4. Reduce hidden dimensions
"model": {
    "custom_model_config": {
        "hidden_dim": 64,  # was 128
    }
}

# 5. Disable GPU
"num_gpus": 0,  # Force CPU
```

---

### Issue 5: Training very slow

**Check:**
```python
# Monitor GPU utilization
nvidia-smi -l 1  # Refresh every 1 second

# Check if workers are blocked
ps aux | grep python  # Look for 4+ python processes
```

**Fixes:**

```python
# 1. Enable GPU compilation
"torch_compile_enabled": True,

# 2. Increase rollout workers
"num_rollout_workers": 8,  # Parallel collection

# 3. Increase fragment length (more steps per collection)
"rollout_fragment_length": 1024,  # was 512
```

---

## Manual Testing Checklist

### Before First Training Run

- [ ] `python verify_phase2.py` passes all 4 tests
- [ ] AirSim simulator running (or set `skip_env_check=True`)
- [ ] GPU available (or set `num_gpus: 0`)
- [ ] Enough disk space: ~5GB for checkpoints + logs
- [ ] Ray cluster not already running: `ray stop`

### During Training

- [ ] Check TensorBoard: `tensorboard --logdir=logs`
- [ ] Monitor system: `nvidia-smi` (GPU), `top` (CPU), `df -h` (disk)
- [ ] Logs written to `logs/training.log`
- [ ] No error messages in stderr

### After Training

- [ ] Checkpoint saved to `checkpoints/`
- [ ] Metrics exported to `results/training_metrics.json`
- [ ] Can load model: `model.restore(checkpoint_path)`

---

## Advanced Debugging

### Attach Debugger to RLlib Worker

```python
# In training/train.py, inside training loop:
import pdb

if iteration == 10:  # Break at iteration 10
    pdb.set_trace()
    result = self.algo.train()
    # Now use debugger commands: n, s, c, p <var>, etc.
```

### Inspect Model State During Training

```python
# Add callback to training loop
for iteration in range(1, num_iterations + 1):
    result = algo.train()
    
    if iteration % 100 == 0:
        # Inspect weights
        for name, param in algo.get_policy().model.named_parameters():
            print(f"{name}: mean={param.data.mean():.4f}, "
                  f"std={param.data.std():.4f}, "
                  f"norm={param.data.norm():.4f}")
```

### Trace Environment Execution

```python
# In envs/disaster_env.py add logging:
import logging
logger = logging.getLogger(__name__)

def step(self, actions):
    logger.debug(f"Step {self.step_count}: actions={actions}")
    obs, rewards, dones, _, info = super().step(actions)
    logger.debug(f"  rewards={rewards}, dones={dones}")
    return obs, rewards, dones, False, info

# Enable debug logging:
logging.basicConfig(level=logging.DEBUG)
```

---

## Metrics Interpretation

### Key Metrics

| Metric | Interpretation | Healthy Range |
|--------|----------------|---------------|
| `episode_reward_mean` | Average return per episode | Increasing over time |
| `episode_len_mean` | Avg episode length | 500-1000 steps |
| `policy_loss` | Actor loss | Decreasing |
| `value_loss` | Critic loss | Decreasing |
| `entropy` | Policy randomness | > 0.5 (not too deterministic) |
| `grad_norm` | Gradient magnitude | 0.01-1.0 |

### Red Flags

| Symptom | Likely Cause |
|---------|-------------|
| Loss → NaN | Explodingradients |
| Reward plateau | Premature convergence |
| Slow reward increase | Low learning rate |
| High entropy but low reward | Poor exploration strategy |
| GPU utilization < 20% | Bottleneck in CPU/data loading |

---

## Recovery Procedures

### Resume Interrupted Training

```bash
# Find latest checkpoint
ls -lt checkpoints/ | head -1

# Resume
python training/train.py --checkpoint checkpoints/checkpoint-50
```

### Rollback to Earlier Checkpoint

```bash
# If training diverged, load earlier checkpoint
checkpoint_num=25
python training/train.py --checkpoint checkpoints/checkpoint-${checkpoint_num}

# Reduce learning rate for fine-tuning
# (edit training/rllib_config.py, set lr=1e-4)
```

### Extract Metrics for Analysis

```python
# Extract and plot metrics
import json
import matplotlib.pyplot as plt

with open('results/training_metrics.json') as f:
    data = json.load(f)

iterations = [m['iteration'] for m in data]
rewards = [m['episode_reward_mean'] for m in data]

plt.plot(iterations, rewards)
plt.xlabel('Iteration')
plt.ylabel('Avg Episode Reward')
plt.savefig('training_progress.png')
print("✓ Saved training_progress.png")
```

---

## Support & Resources

- **RLlib Docs:** https://docs.ray.io/en/latest/rllib/
- **Gymnasium:** https://gymnasium.farama.org/api/spaces/
- **PyTorch Geometric:** https://pytorch-geometric.readthedocs.io/
- **PyTorch Debugging:** https://pytorch.org/docs/stable/autograd.html#profiling-python-function

---

**Last Updated:** 2025  
**Maintainer:** UAV Swarm Simulation Team

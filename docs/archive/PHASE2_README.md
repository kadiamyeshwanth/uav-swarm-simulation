
# Phase 2: GNN Policy + RLlib Training

## Overview

Phase 2 implements multi-agent deep reinforcement learning for UAV swarm coordination using a Graph Neural Network (GNN) policy with RLlib PPO training.

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| **GNN Policy** | `models/gnn_policy.py` | Raw PyTorch GNN implementation |
| **RLlib Wrapper** | `models/rllib_gnn.py` | ModelV2 interface for RLlib |
| **Environment** | `envs/disaster_env.py` | Multi-agent gymnasium environment |
| **Training Loop** | `training/train.py` | RLlib PPO orchestration |
| **Verification** | `verify_phase2.py` | Tests for integration |

---

## Architecture

### GNN Policy Network

**File:** `models/gnn_policy.py`

```
Input: Flattened observations (batch_size × num_agents × obs_dim)
  ↓
GNN Encoder:
  - Node features: PyG GraphConv layers
  - Dynamic graph: Attention-based edge weights
  - Output: Encoded node representations (hidden_dim=128)
  ↓
Actor Head:
  - Maps to action logits (dim=4, continuous actions)
  ↓
Critic Head:
  - Maps to value estimates (dim=1)
```

**Key Features:**
- **Dynamic graphs:** Edge weights computed via attention mechanism
- **Multi-head attention:** 4 heads for diverse feature interactions
- **Gradient stability:** LayerNorm + Residual connections
- **Efficient:** GraphConv is more efficient than dense attention for sparse graphs

### RLlib Integration

**File:** `models/rllib_gnn.py`

```
RLlib PolicyNetwork:
  ↓
ModelV2 Wrapper (handles gym spaces, state).
  ↓
GNN Forward Pass
  ↓
Actor Logits + Value Estimate
  ↓
RLlib PPO Loss Computation
```

**Responsibilities:**
- Convert Gymnasium spaces to model input format
- Handle batching and variable sequence lengths
- Compute value function for PPO
- Support distributed training across multiple workers

### Training Configuration

**File:** `training/rllib_config.py`

```python
{
    "lr": 3e-4,                    # Adam learning rate
    "gamma": 0.99,                 # Discount factor
    "lambda": 0.95,                # GAE lambda
    "clip_param": 0.2,             # PPO clip range
    "entropy_coeff": 0.01,         # Entropy regularization
    "vf_coeff": 0.5,               # Value function weight
    
    "train_batch_size": 4096,      # Samples per iteration
    "sgd_minibatch_size": 128,     # SGD mini-batch
    "num_sgd_iter": 20,            # SGD passes per iteration
    
    "num_rollout_workers": 4,      # Parallel environment workers
    "num_envs_per_worker": 2,      # Envs per worker
    "rollout_fragment_length": 512,# Episode steps per worker
}
```

---

## Usage

### 1. Verify Installation

Test all components are properly integrated:

```bash
python verify_phase2.py
```

Expected output:
```
======================================================================
  PHASE 2 VERIFICATION — GNN Policy + RLlib Integration
======================================================================
[TEST 1] GNNPolicyNetwork Forward Pass
  ✓ Shapes correct
  ✓ Sample action: tensor([0.123, -0.456, 0.789, -0.234])
  ✓ Sample value: 0.1234

[TEST 2] RLlib ModelV2 Wrapper
  ✓ RLlib interface correct
  ✓ Sample actions: tensor([0.456, -0.123, 0.234, 0.678])
  ✓ Sample values: 0.4567

[TEST 3] DisasterEnv → GNNModelV2 Integration
  ✓ Integration successful
  ✓ Actions ready to send to env.step()

[TEST 4] Simulated PPO Training Step
  ✓ Gradient update successful
  ✓ Gradient norms clipped (max=0.5)
  ✓ Ready for RLlib PPO training!

📊 PHASE 2 VERIFICATION SUMMARY
  Passed: 4/4
  Failed: 0/4

✅ ALL TESTS PASSED — Ready for training!

  Next step:
    python training/train.py
```

### 2. Start Training

Launch RLlib PPO training:

```bash
python training/train.py
```

Optional flags:
```bash
python training/train.py \
  --local                    # Single-process training (debugging)
  --steps 5000000            # Custom total steps (default: 10M)
  --checkpoint ./checkpoints/latest  # Resume from checkpoint
  --tensorboard              # Enable TensorBoard dashboard
```

### 3. Monitor Training

**TensorBoard:**
```bash
tensorboard --logdir=./logs
# Open http://localhost:6006
```

**Checkpoint Structure:**
```
checkpoints/
├── checkpoint-1/
│   ├── checkpoint-1.pkl          # Algorithm state
│   ├── model.pkl                 # Weights
│   └── rllib_checkpoint.json     # Metadata
├── checkpoint-2/
├── ...
└── checkpoint-latest → checkpoint-50/  # Symlink to latest
```

**Metrics Logged:**
- `episode_reward_mean` — Average episode reward
- `episode_len_mean` — Average episode length
- `policy_loss` — Actor loss (PPO)
- `value_loss` — Critic loss (MSE)
- `entropy` — Policy entropy (exploration)
- `grad_norm` — Gradient magnitude
- `lr` — Learning rate (can decay)

---

## Training Workflow

### Iteration Step

```
1. Rollout Phase (parallel workers):
   - Collect 4096 transitions from 4 workers × 2 envs each
   - Each worker: Reset env, collect steps, compute advantages

2. Training Phase (main process):
   - Load batch into GPU/CPU
   - SGD loop (20 passes over data):
     * Forward pass through GNN
     * Compute PPO loss (actor + critic + entropy)
     * Backward pass, clip gradients, update weights

3. Checkpoint (every N iterations):
   - Save algorithm state
   - Dump metrics to JSON
   - Log training progress
```

### Expected Progression

| Iteration | Episode Reward | Coverage | Energy Used |
|-----------|---------------|----------|-------------|
| 1         | ~-500 (random) | 2-5%     | 80-95%      |
| 100       | ~-200         | 10-15%   | 70-80%      |
| 500       | ~-50          | 30-40%   | 60-70%      |
| 1000      | ~50-100       | 50-60%   | 40-50%      |
| 2000+     | ~150-300      | 70-80%   | 20-30%      |

*Note: Exact values depend on reward function, environment difficulty, and random seed.*

---

## Key Files Reference

### `models/gnn_policy.py`

```python
class GNNPolicyNetwork(nn.Module):
    """
    Graph neural network policy for multi-agent UAV coordination.
    
    Args:
        obs_dim (int): Observation feature dimension
        action_dim (int): Action space dimension
        hidden_dim (int): Hidden layer dimension
        num_layers (int): Number of GNN layers
        num_heads (int): Number of attention heads
    
    Forward:
        Input: (batch_size × num_agents, obs_dim)
        Output:
            - action_logits: (batch_size × num_agents, action_dim)
            - values: (batch_size × num_agents, 1)
    """
```

### `models/rllib_gnn.py`

```python
class GNNModelV2(TorchModelV2, nn.Module):
    """
    RLlib adapter for GNNPolicyNetwork.
    
    Handles:
    - Gymnasium space conversion
    - Batching and padding
    - Value function output
    - State management for recurrent policies
    
    Args:
        obs_space: Gymnasium Box space
        action_space: Gymnasium Box space
        num_outputs: Action dimension
        model_config: Dict with GNN hyperparameters
        name: Model identifier
    """
```

### `training/train.py`

```python
class TrainingOrchestrator:
    """
    Orchestrates RLlib training:
    - Ray initialization
    - Environment registration
    - Algorithm configuration
    - Training loop
    - Checkpointing & metrics
    """
    
    def train(self):
        # Main loop: orchestrator.train()
        # Handles interrupts gracefully
        # Saves metrics & checkpoints
```

---

## Troubleshooting

### Issue: "Module not found: models.rllib_gnn"

**Solution:** Ensure `__init__.py` exists in `models/` directory:
```bash
touch models/__init__.py
```

### Issue: "CUDA out of memory"

**Solution:** Reduce batch size in `training/rllib_config.py`:
```python
"train_batch_size": 2048,  # was 4096
"sgd_minibatch_size": 64,  # was 128
```

### Issue: "DisasterEnv not found"

**Solution:** Register in `training/train.py`:
```python
from gymnasium.envs.registration import register
register(
    id="DisasterEnv-v0",
    entry_point="envs.disaster_env:DisasterEnv",
    max_episode_steps=1000,
)
```

### Issue: Training is very slow

**Solution:** 
- Ensure `num_rollout_workers > 1` for parallelization
- Check if using GPU: `torch.cuda.is_available()`
- Profile with: `python -m cProfile -s cumtime training/train.py`

---

## Next Steps (Phase 3)

After Phase 2 training completes:

1. **Evaluate learned policy**: `scripts/eval_policy.py`
2. **Visualize behavior**: `scripts/visualize_swarm.py`
3. **Deploy to AirSim**: `scripts/deploy_model.py`
4. **Compare baselines**: `scripts/benchmark.py`

---

## References

- **RLlib PPO:** https://docs.ray.io/en/latest/rllib/algorithms/ppo.html
- **PyTorch Geometric:** https://pytorch-geometric.readthedocs.io/
- **Gymnasium:** https://gymnasium.farama.org/
- **GAE:** Schulman et al. (2015) — High-Dimensional Continuous Control Using Generalized Advantage Estimation

---

**Author:** UAV Swarm Simulation Team  
**Date:** 2025  
**Status:** Active Development

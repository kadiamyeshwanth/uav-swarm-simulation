RLlib Multi-Agent UAV Swarm for Disaster Rescue — PHASE 1
═══════════════════════════════════════════════════════════════════════════

📋 PHASE 1 CHECKLIST
═══════════════════════════════════════════════════════════════════════════

✅ RLlib Architecture Explained
   • Algorithm (PPO) as a training harness vs standard PyTorch training loop
   • MultiAgentEnv pattern: act_dict, obs_dict, reward_dict per step
   • Shared policy: one neural network feeds all 4 agents
   • RolloutWorkers: parallel data collection
   
✅ Installation Commands Provided
   • ray[rllib] + PyTorch + torch_geometric installed
   • CUDA 13.0 compatible wheels for RTX 3050
   
✅ DisasterEnv Complete (envs/disaster_env.py)
   • 4 UAVs: drone_0, drone_1, drone_2, drone_3
   • Observation: Box(20,) = [x, y, z, vx, vy, vz, battery, coverage_ratio, 9×neighbor_positions]
   • Action: Box(4,) = [roll, pitch, yaw_rate, throttle] ∈ [-1, 1]
   • Reward: coverage_bonus - energy_penalty (+ rescue_bonus in Phase 3)
   • Coverage grid: 50×50 cells, binary tracking
   • Async drone control via asyncio
   
✅ RLlib PPO Config (training/rllib_config.py)
   • get_ppo_config(): PPOConfig with all hyperparameters
   • get_run_config(): Checkpoint + logging setup
   • Multi-agent mapping: "shared_policy" for all 4 agents
   • num_workers=2 (Windows-safe)
   • num_gpus=1 (RTX 3050)
   
✅ Verification Script (verify_phase1.py)
   • Test env instantiation
   • Call reset() → validates obs_dict structure
   • Call step() 10 times → rewards stable
   • Check coverage grid
   • Print observations


🚀 HOW TO RUN PHASE 1
═══════════════════════════════════════════════════════════════════════════

Step 1: Ensure AirSim is running in Unreal Engine
   • Open Unreal Engine with your AirSim project
   • Click ▶ PLAY to start simulation
   • 5 drones should be visible in the landscape

Step 2: Run verification
   python verify_phase1.py
   
   Expected output:
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   [TEST 1] Creating environment...
     ✓ Environment created
   
   [TEST 2] Calling env.reset()...
     ✓ drone_0: obs shape (20,), range [-0.999, 0.987]
     ✓ drone_1: obs shape (20,), range [-0.876, 0.765]
     ✓ drone_2: obs shape (20,), range [-0.543, 0.234]
     ✓ drone_3: obs shape (20,), range [-0.123, 0.999]
   
   [TEST 3] Running 10 environment steps...
     Step  0: drone_0=  3.21 drone_1=  2.87 drone_2=  1.43 drone_3=  2.65 
     Step  9: drone_0=  1.07 drone_1=  0.82 drone_2=  1.23 drone_3=  0.95  ← final step
   
   [TEST 4] Coverage map stats...
     ✓ Cells explored: 45 / 2500
     ✓ Coverage: 1.8%
   
   [TEST 5] Final observation snapshot...
     drone_0:
       Position (norm):   x= 0.123 y=-0.045 z=-0.234
       Velocity (norm):  vx= 0.087 vy= 0.156 vz=-0.032
       Battery:           1.000
       Coverage ratio:    0.018
   
   ✅ ALL TESTS PASSED — DisasterEnv is ready for RLlib training!


📁 FILE STRUCTURE (PHASE 1)
═══════════════════════════════════════════════════════════════════════════

uav_swarm_simulation/
├── __init__.py
├── verify_phase1.py                    ← Run this first
├── envs/
│   ├── __init__.py
│   └── disaster_env.py                 ← MultiAgentEnv implementation (790 lines)
├── models/
│   ├── __init__.py
│   └── (Phase 2: GNN policy here)
├── audio/
│   ├── __init__.py
│   └── (Phase 3: MUSIC/GHDSS here)
├── vision/
│   ├── __init__.py
│   └── (Phase 4: YOLOv3 here)
├── training/
│   ├── __init__.py
│   ├── rllib_config.py                 ← RLlib config
│   └── (Phase 2: train.py here)
├── results/
│   ├── __init__.py
│   ├── evidence/
│   └── (Phase 5: metrics.csv here)
├── logs/                               ← TensorBoard event files
└── checkpoints/                        ← RLlib checkpoints


🔍 KEY ARCHITECTURE DECISIONS EXPLAINED
═══════════════════════════════════════════════════════════════════════════

1. Why MultiAgentEnv instead of separate Envs?
   • Single step() call handles all 4 drones simultaneously
   • Shared reward pool encourages cooperation
   • Simpler RLlib mapping: all agents → one policy

2. Why Observation Space = (20,)?
   • Self state (7): x, y, z, vx, vy, vz, battery
   • Global state (1): coverage_ratio (helps agents know when exploration done)
   • Neighbor positions (12): relative positions of 3 other drones (4D each)
   • Observation is normalized to [-1, 1] for stable NN training

3. Why Action Space = (4,)?
   • [roll, pitch, yaw_rate, throttle]: standard drone control
   • Normalized to [-1, 1]: easier for PPO to learn
   • Mapped to AirSim velocities: vx = pitch * cruise_speed, etc.

4. Why asyncio for drone commands?
   • Send all 4 commands in parallel (I/O-bound network calls)
   • Don't wait serial: send drone_0 → wait → send drone_1
   • Saves time: 4 parallel requests ≈ 1 serial request
   • Code: futures = [client.moveByVelocityAsync(...) for each drone]
           then: [f.join() for f in futures]

5. Why Coverage Grid is 50×50 (not 100×100)?
   • 200m × 200m environment → 4m per cell
   • Prevents reward spamming: only reward on FIRST visit to cell
   • Promotes exploration early, exploitation late

6. Why shared_policy (not separate policies)?
   * All drones face similar decision: "explore" vs "go-to-target"
   * One policy generalizes better than 4 separate policies
   * Less compute: train 1 network instead of 4
   * More sample-efficient: all 4 agents' experience helps one policy


⚙️ HYPERPARAMETERS (Phase 1 → Phase 2 Tuning Checklist)
═══════════════════════════════════════════════════════════════════════════

In training/rllib_config.py:

learning_rate=3e-4
  ← Conservative for stability. If loss plateau, try 1e-4. If diverge, try 5e-5.

clip_param=0.2
  ← Standard PPO. Keep unless policy updates too slowly (rare).

entropy_coeff=0.01
  ← Controls exploration. Higher = more random. Lower = more exploit.
  ← Currently decays 0.01 → 0.001 over 80% of training.

train_batch_size=4000
  ← Collect 4000 transitions before updating policy. 
  ← If OOM GPU: reduce to 2000.
  ← If policy unstable: increase to 8000.

num_workers=2
  ← Parallel data collection. Windows limit is ~4. Don't increase.

num_gpus=1
  ← Use your RTX 3050. Keep 1.

num_sgd_iter=20
  ← Do 20 gradient steps per training iteration. Increase if underfitting.


⏭️ NEXT PHASE (Phase 2)
═══════════════════════════════════════════════════════════════════════════

Phase 2 will:
  1. Build GNNEncoder (GATConv-based graph neural network)
  2. Register as custom RLlib ModelV2
  3. Explain why GAT > GraphSAGE for UAV swarms
  4. Create training/train.py with full training loop
  5. Add TensorBoard logging
  6. Test 50 training iterations

Sign-off when you're ready:
   "Phase 1 verification ✅ — ready for Phase 2"


❓ COMMON ISSUES & FIXES
═══════════════════════════════════════════════════════════════════════════

Issue: "ModuleNotFoundError: No module named 'ray'"
Fix:   pip install "ray[rllib]"

Issue: "ConnectionRefusedError: Failed to connect to AirSim"
Fix:   Make sure Unreal Engine is running with ▶ PLAY pressed

Issue: "CUDA out of memory"
Fix:   Reduce train_batch_size to 2000 in rllib_config.py

Issue: "asyncio.TimeoutError in _send_drone_actions"
Fix:   AirSim might be slow; increase timeout in disaster_env.py line ~320

Issue: "Observation norm out of [-1, 1] bounds"
Fix:   This means drone went out of bounds. _is_out_of_bounds() will terminate episode.


📚 READING THE CODE
═══════════════════════════════════════════════════════════════════════════

Start with: verify_phase1.py
  → Understand expected env behavior

Then read: envs/disaster_env.py
  → Key methods:
    • __init__(): Define spaces
    • reset(): Initialize 4 drones at AirSim
    • step(): Send actions, collect obs/reward
    • _send_drone_actions(): Async velocity commands
    • _compute_reward(): Coverage + energy formulas
    • _update_coverage_map(): Grid tracking

Then read: training/rllib_config.py
  → Key sections:
    • .environment(): Register DisasterEnv
    • .multi_agent(): Map agents to shared_policy
    • .training(): PPO hyperparameters
    • .resources(): GPU/CPU allocation
    • .rollouts(): Worker config


✍️ PHASE 1 SIGN-OFF
═══════════════════════════════════════════════════════════════════════════

Before proceeding to Phase 2, confirm:

[ ] DisasterEnv instantiates without error
[ ] env.reset() returns obs_dict with shape {"drone_0": (20,), ...}
[ ] env.step(action_dict) runs 10 times without crash
[ ] Coverage grid updates (should see >0 cells explored)
[ ] All observations are in [-1, 1] range

Run: python verify_phase1.py
Then reply: "✅ Phase 1 complete — proceeding to Phase 2"

═══════════════════════════════════════════════════════════════════════════

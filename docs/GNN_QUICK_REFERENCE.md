"""
================================================================================
QUICK REFERENCE: GNN SYSTEM DIAGRAMS & FORMULAS
================================================================================


1. COMPLETE SYSTEM DATAFLOW
═════════════════════════════════════════════════════════════════════════════

                        AirSim Simulator (5 Drones)
                               ↓ ↓ ↓ ↓ ↓
                    ┌──────────────────────────┐
                    │  Telemetry per Drone:     │
                    │  • Position [x,y,z]       │
                    │  • Velocity [vx,vy,vz]    │
                    │  • Battery level          │
                    │  • Task status            │
                    └──────────────────────────┘
                               ↓
                    ┌──────────────────────────┐
                    │  Graph Builder            │
                    │  Input: 5 positions       │
                    │  Output: PyG Data object  │
                    │  • Nodes: [5,9]           │
                    │  • Edges: [2,E]           │
                    │  • Attr: [E,2]            │
                    └──────────────────────────┘
                               ↓╭─ rescue_flags [0 or 1]
                               ↓
    ┌──────────────────────────────────────────┐
    │      UNIFIED GNN-PPO AGENT                │
    │                                          │
    │  ┌───────────────────────────────────┐   │
    │  │ GNN Communication Layer (GAT)     │   │
    │  │ In:  [5,9] + graph + [E,2]       │   │
    │  │ Out: [5,64] enriched states      │   │
    │  └───────────────────────────────────┘   │
    │               ↓ ↓ ↓ ↓ ↓                   │
    │  ┌───────────────────────────────────┐   │
    │  │ Rescue Broadcast (Multi-task)     │   │
    │  │ In:  rescue_flags + graph         │   │
    │  │ Out: alarm_urgency [0-1]^5        │   │
    │  └───────────────────────────────────┘   │
    │               ↓ ↓ ↓ ↓ ↓                   │
    │  ┌───────────────────────────────────┐   │
    │  │ Task Allocation (Node Classify)   │   │
    │  │ In:  [5,64] + urgency [5]        │   │
    │  │ Out: task_dist [5,3]             │   │
    │  │      {PATROL, RESCUE, SUPPORT}   │   │
    │  └───────────────────────────────────┘   │
    │               ↓ ↓ ↓ ↓ ↓                   │
    │  ┌───────────────────────────────────┐   │
    │  │ PPO Actor (MHA)                   │   │
    │  │ In:  [5,64] enriched              │   │
    │  │ Out: μ,σ distribution [5,3]      │   │
    │  └───────────────────────────────────┘   │
    │               ↓ ↓ ↓ ↓ ↓                   │
    │  ┌───────────────────────────────────┐   │
    │  │ Action Sampling + Exploration     │   │
    │  │ Out: actions [5,3] ∈ [-1,1]^3    │   │
    │  └───────────────────────────────────┘   │
    └──────────────────────────────────────────┘
                               ↓
                    ┌──────────────────────────┐
                    │  Smooth Movement         │
                    │  Scale: [-1,1] → physics │
                    │  Apply damping & interp  │
                    └──────────────────────────┘
                               ↓
                    ┌──────────────────────────┐
                    │  AirSim: Execute         │
                    │  Send velocity commands  │
                    └──────────────────────────┘
                               ↓
                    ┌──────────────────────────┐
                    │  Environment Step        │
                    │  Physics simulation      │
                    │  Reward computation      │
                    │  Return: obs, rewards    │
                    └──────────────────────────┘
                               ↓
                    PPO Storage (for update)
                    + Rescue Broadcast (async)


2. GNN MESSAGE PASSING FORWARD PASS EQUATION
═════════════════════════════════════════════════════════════════════════════

Layer 1 (GAT with 4 Heads):
  ┌─────────────────────────────────────────────────────────┐
  │ For each drone i:                                       │
  │   x_i^(0) ∈ ℝ^9        (raw input: position+battery...)│
  │                                                         │
  │   For each neighbor j:                                 │
  │     a_ij = MLP([W_l*x_i^(0) || W_l*x_j^(0)]) att.score│
  │     α_ij = exp(LeakyReLU(a_ij)) / Σ_k exp(a_ik)  weight│
  │     m_ij = e_ij * α_ij * W_h*x_j^(0)             message│
  │                                                         │
  │   x̃_i^(h) = σ(∑_j m_ij)                     per-head   │
  │                                                         │
  │ Concatenate 4 heads:                                   │
  │ x_i^(1) = [x̃_i^(h1) || x̃_i^(h2) || x̃_i^(h3) || x̃_i^(h4)]│
  │        ∈ ℝ^256                                         │
  │                                                         │
  │ After ReLU:                                            │
  │ x_i^(1) = ReLU(x_i^(1))                ∈ ℝ^256         │
  └─────────────────────────────────────────────────────────┘

Layer 2 (GAT with 1 Head):
  ┌─────────────────────────────────────────────────────────┐
  │ For each drone i:                                       │
  │   x_i^(1) ∈ ℝ^256                                       │
  │                                                         │
  │   For each neighbor j:                                 │
  │     Repeat attention mechanism with single head:       │
  │     x_i^(2) = σ(∑_j α_ij * W * x_j^(1))               │
  │             ∈ ℝ^64                                     │
  │                                                         │
  │ Output (to PPO Actor):                                 │
  │ z_i = x_i^(2) ∈ ℝ^64       (enriched state)           │
  └─────────────────────────────────────────────────────────┘

Graphical:
  Input nodes [5×9]:
    Drone1 [x₁,y₁,z₁,vx₁,vy₁,vz₁,bat₁,stat₁,flag₁]
    Drone2 [x₂,y₂,z₂,vx₂,vy₂,vz₂,bat₂,stat₂,flag₂]
    ...
    Drone5 [x₅,y₅,z₅,vx₅,vy₅,vz₅,bat₅,stat₅,flag₅]
           ↓ edges based on distance
    GAT Layer 1
           ↓
    Nodes [5×256] (4 heads concatenated)
           ↓
    GAT Layer 2
           ↓
    Nodes [5×64] (refined embeddings)
           ↓ to PPO Actor
    Actions [5×3]


3. RESCUE BROADCAST MESSAGE PASSING
═════════════════════════════════════════════════════════════════════════════

Initial State:
  rescue_flags = [0, 1, 0, 0, 0]    ← Only Drone2 detected
                    ↑

Hop 0 (Detector):
  u_i = rescue_flags_i
  u = [0, 1, 0, 0, 0]

Hop 1 (Neighbors of Detector):
  For each drone i:
    if neighbors_include_detector:
      u_i = max(u_i, 0.7 * detector_urgency)
  
  Graph edges (example): (1,0), (1,2), (1,3), (1,4), (2,1)
  Drone0 neighbor of Drone1 → u₀ = max(0, 0.7*1.0) = 0.7
  Drone2 neighbor of Drone1 → u₂ = max(0, 0.7*1.0) = 0.7
  Drone3 neighbor of Drone1 → u₃ = max(0, 0.7*1.0) = 0.7
  Drone4 neighbor of Drone1 → u₄ = max(0, 0.7*1.0) = 0.7
  
  u = [0.7, 1.0, 0.7, 0.7, 0.7]

Hop 2 (Neighbors of Neighbors):
  For drones not directly connected to detector:
    u_i = max(u_i, 0.4 * max(neighbor_urgencies))
  
  Example: Drone2 might have neighbor Drone4 (not connected to Drone1)
  u₂ = max(0.7, 0.4 * max(neighbors of Drone2)) = 0.7 (unchanged)
  
  u = [0.7, 1.0, 0.7, 0.7, 0.7]  (saturated after 1 hop in this topology)

Result:
  Drones 0,2,3,4 see urgency signal
  → Will bias toward rescue behavior via PPO
  → Term added to observation: obs.urgency_signal


4. TASK ALLOCATION NODE CLASSIFICATION
═════════════════════════════════════════════════════════════════════════════

Input (per drone):
  • Node embedding: z_i ∈ ℝ^64  (from GNN communication)
  • Alarm urgency: u_i ∈ [0,1]
  • Concatenate: x_task = [z_i, u_i] ∈ ℝ^65

FC Network:
  ┌──────────────────────────────────────────┐
  │ input [65]                               │
  │    ↓                                     │
  │ Dense(128) + ReLU + Dropout(0.2)        │
  │    ↓                                     │
  │ Dense(64) + ReLU + Dropout(0.2)         │
  │    ↓                                     │
  │ Dense(3)  [logits for 3 classes]        │
  │    ↓                                     │
  │ Softmax → [p_patrol, p_rescue, p_support]│
  │    ↓                                     │
  │ argmax → task ∈ {0, 1, 2}               │
  └──────────────────────────────────────────┘

Decision Examples (Learned):

  Scenario A: High urgency + Healthy battery
    • z_i shows nearby drones in need
    • u_i = 0.9 (rescue urgent)
    • p_rescue = 0.85 ✓ GO RESCUE!

  Scenario B: Low battery + High urgency
    • z_i shows nearby drone already rescuing
    • u_i = 0.7, battery_i = 15%
    • p_support = 0.70, p_rescue = 0.20
    • Decision: SUPPORT (hover nearby, preserve battery)

  Scenario C: No rescue, High battery
    • u_i = 0.0 (no signal)
    • z_i = normal state
    • p_patrol = 0.95 ✓ CONTINUE PATROL


5. ATTENTION WEIGHT VISUALIZATION
═════════════════════════════════════════════════════════════════════════════

What attention weights show:
  α_ij = "How much Drone i pays attention to Drone j"

Example (4-head attention, timestep t):

  Head 1 (Spatial Proximity):
    From\To    D0    D1    D2    D3    D4   (Drone indices)
    D0        0.30  0.40  0.20  0.05  0.05  ← Close to D1
    D1        0.40  0.30  0.15  0.10  0.05
    D2        0.20  0.15  0.35  0.20  0.10
    D3        0.05  0.10  0.20  0.40  0.25  ← Close to D4
    D4        0.05  0.05  0.10  0.25  0.55  ← Strong focus on itself

  Head 2 (Battery Consciousness):
    D0        0.10  0.20  0.30  0.25  0.15
    D1        0.15  0.20  0.35  0.20  0.10
    D2        0.40  0.35  0.10  0.10  0.05  ← Pays attn to healthy drones
    D3        0.35  0.30  0.20  0.10  0.05  ← Low battery, seeking help
    D4        0.10  0.10  0.20  0.30  0.30

  Interpretation:
    ✓ D1 listens to nearby D0 (α₁₀ = 0.40)
    ✓ D3 listens to battery-healthy D0 (α₃₀ = 0.35)
    ✓ Each drone self-attends significantly (diagonal ~0.3-0.55)

Research Value:
  • Plot attention heatmaps → see emergent swarm behavior
  • Analyze when cooperation happens (high neighbor attention)
  • Identify failure modes (ignoring critical neighbors)


6. TRAINING LOSS FUNCTION
═════════════════════════════════════════════════════════════════════════════

Total Loss = L_ppo + λ_task * L_task + λ_obs * L_obs

L_ppo = PPO Clipped Objective (from PPO paper):
  ┌─────────────────────────────────────────────────────────┐
  │ L_ppo = -E[min(r_t * Â_t, clip(r_t, 1-ε, 1+ε) * Â_t)] │
  │         - c_1 * S[π(s_t)]                              │
  │                                                         │
  │  where:                                                 │
  │  • r_t = π_new(a|s) / π_old(a|s)  [probability ratio]  │
  │  • Â_t = R_t - V(s_t)  [advantage estimate]           │
  │  • ε = 0.2  [clip range]                               │
  │  • S[π] = -Σ π(a|s) log π(a|s)  [entropy bonus]       │
  │  • c_1 = 0.01  [entropy weight]                        │
  └─────────────────────────────────────────────────────────┘

L_task = Task Allocation Auxiliary Loss:
  ┌─────────────────────────────────────────────────────────┐
  │ L_task = CrossEntropy(task_logits, task_labels)        │
  │                                                         │
  │  where:                                                 │
  │  • task_logits ∈ ℝ^[N, 3]  [FC network output]        │
  │  • task_labels ∈ {0,1,2}^N  [ground truth task]       │
  │                                                         │
  │  (Ground truth comes from: label=1 if rescued,         │
  │   label=2 if nearby rescuer, label=0 otherwise)       │
  └─────────────────────────────────────────────────────────┘

L_obs = Obstacle Prediction Auxiliary Loss:
  ┌─────────────────────────────────────────────────────────┐
  │ L_obs = MSE(predicted_obstacles, actual_lidar)         │
  │                                                         │
  │  where:                                                 │
  │  • predicted_obstacles = model(node_features)          │
  │  • actual_lidar = closest LiDAR point per drone        │
  │                                                         │
  │  (Encourages model to learn obstacle patterns)        │
  └─────────────────────────────────────────────────────────┘

Hyperparameters:
  λ_task = 0.5  (task allocation weight)
  λ_obs = 0.1   (obstacle weight)

Intuition:
  • L_ppo: Main policy learning
  • L_task: Auxiliary supervision (helps swarm coordinate)
  • L_obs: Obstacle awareness (improves safety)
  • Sum: Multi-task learning improves sample efficiency


7. EMERGENT BEHAVIORS (What the Network Learns)
═════════════════════════════════════════════════════════════════════════════

After training on 1000 episodes:

Behavior 1: Load-Balanced Rescue
  Episode N: Drone1 rescues
  Episode N+1: Drone3 rescues (different drone)
  Reason: Task allocation network learns to spread load
  Not hardcoded: Just emerges from reward structure

Behavior 2: Collective Obstacle Avoidance
  • One drone detects rubble ahead
  • Other drones don't get direct visualization
  • But GNN propagates obstacle bearing
  • All drones naturally veer around obstacle
  Result: Learned coordination without direct communication

Behavior 3: Complementary Search Patterns
  • Early training: All drones move same direction
  • Later training: Drones diverge naturally
  • Reason: GNN learns neighbors repeat paths (inefficient)
  • Result: Swarm spreads, covers more area

Behavior 4: Battery-Aware Assistance
  • High battery drones → Go rescue
  • Low battery drones → Support (hover, conserve)
  • Not rule-based: Network learns from training signal
  • Result: Swarm self-organizes by energy state

Behavior 5: Adaptive Communication
  • Important neighbors → high attention weight
  • Noisy neighbors → low attention
  • Learned automatically
  • Result: Drones focus on relevant signals


═════════════════════════════════════════════════════════════════════════════

Use these quick diagrams to understand the system at a glance!
Refer to full documentation for details.
"""

# Documentation file

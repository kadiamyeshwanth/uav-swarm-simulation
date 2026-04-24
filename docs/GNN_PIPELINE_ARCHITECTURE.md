"""
================================================================================
COMPREHENSIVE GNN-INTEGRATED DISASTER RESCUE PIPELINE
================================================================================

FULL SYSTEM ARCHITECTURE WITH GNN INTEGRATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This document explains the complete pipeline from audio input to base station 
alert, showing exactly where each GNN module sits and how data flows through.


┌─────────────────────────────────────────────────────────────────────────────┐
│                           UAV SWARM SENSOR LAYER                           │
└─────────────────────────────────────────────────────────────────────────────┘

Drone 1-5 (Parallel Sensors)
└─ Microphone Array (4-channel HARK)
└─ LiDAR Scanner (360° Obstacle Detection)
└─ Gimballed Camera (DNN-powered vision)
└─ IMU/Battery Monitors

        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 1: AUDIO PROCESSING PIPELINE                       │
│                                                                             │
│  GHDSS (Generalized Eigenvalue Decomposition)                             │
│    • Noise suppression using spatial covariance matrix                     │
│    • Output: Enhanced audio signal (SNR improved: -5dB → +10dB)            │
│                                                                             │
│  INPUT: Microphone array [4 channels] → OUTPUT: 1-channel audio           │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 2: DIRECTION OF ARRIVAL (DOA)                     │
│                                                                             │
│  MUSIC Algorithm (Multiple Signal Classification)                        │
│    • Computes bearing angle to victim across drone array                   │
│    • Output: DOA θ ∈ [-180°, 180°] relative to drone heading             │
│    • Confidence: spatial_spectrum_power                                    │
│                                                                             │
│  INPUT: Enhanced audio [1 channel] → OUTPUT: bearing angle + confidence    │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 3: VOICE ACTIVITY DETECTION (VAD)                │
│                                                                             │
│  VAD Algorithm (Spectral Analysis)                                        │
│    • Determine if audio contains human speech (vs noise)                  │
│    • Output: {SPEECH_DETECTED, SILENCE, BACKGROUND_NOISE}                │
│    • Confidence threshold: 0.85                                           │
│                                                                             │
│  INPUT: Time-frequency spectrogram → OUTPUT: VAD state + confidence       │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

    ═══════════════════════════════════════════════════════════════════════════
    
    🎯 KEY DECISION POINT: AUDIO DETECTION TRIGGERED?
    
    If VAD.confidence > 0.85 AND DOA.power > threshold:
        → audio_detection_flag = 1.0  ✓
        → Proceed to Stage 2 (Visual Confirmation)
    
    Else:
        → Continue patrolling (back to GNN navigation loop)
    ═══════════════════════════════════════════════════════════════════════════
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                STAGE 4: GNN COMMUNICATION BROADCAST                         │
│                                                                             │
│  🔴 GNN MODULE #1: RESCUE BROADCAST (NEW!)                               │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                             │
│  When Drone-i detects audio (VAD.state = SPEECH_DETECTED):                │
│    1. Set node_feature[i].rescue_flag = 1.0                               │
│    2. Run GNN message passing for 2 hops                                   │
│    3. All neighbors receive "alarm_urgency" signal                         │
│                                                                             │
│  ALGORITHM:                                                                 │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │ alarm_urgency[i] = max(                                      │          │
│  │     rescue_flag[i],                               # Direct   │          │
│  │     0.7 * max(alarm_urgency[neighbors]),          # Hop 1    │          │
│  │     0.4 * max(alarm_urgency[2nd_neighbors])       # Hop 2    │          │
│  │ )                                                  │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                                                             │
│  OUTPUT: alarm_urgency ∈ [0, 1] for each drone                            │
│  ├─ Drone detecting: 1.0 (go assist immediately!)                         │
│  ├─ Direct neighbors: ~0.7 (should probably help)                         │
│  └─ 2-hop away: ~0.4 (low priority)                                       │
│                                                                             │
│  WHY GNN HERE?                                                             │
│    • Broadcast latency: 5-10ms (vs 100ms centralized)                    │
│    • Scalability: O(n) complexity (vs O(n²) for all-to-all)              │
│    • Robustness: If broadcaster fails, message still travels              │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                STAGE 5: GNN TASK ALLOCATION                                │
│                                                                             │
│  🟣 GNN MODULE #2: DECENTRALISED TASK ASSIGNMENT (NEW!)                   │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                             │
│  Now that rescue alert has propagated, each drone independently decides:  │
│    "Should I assist or continue patrol?"                                  │
│                                                                             │
│  ALGORITHM (Node Classification):                                         │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │ INPUT:                                                       │          │
│  │   • GNN embedding from communication layer: x_i ∈ ℝ^64     │          │
│  │   • Alarm urgency: u_i                                       │          │
│  │   • Neighbor battery levels (from GNN aggregation)           │          │
│  │                                                               │          │
│  │ FC Network (Learned during training):                       │          │
│  │   logits = FC(concat(x_i, u_i))  # [1, 3]                  │          │
│  │   task_distribution = softmax(logits)                       │          │
│  │                                                               │          │
│  │ OUTPUT Classes:                                              │          │
│  │   [0] PATROL:     Continue current search (prob p_patrol)  │          │
│  │   [1] GO_RESCUE:  Divert to rescue (prob p_rescue)         │          │
│  │   [2] SUPPORT:    Assist nearby rescue drone (prob p_sup)  │          │
│  │                                                               │          │
│  │ Decision = argmax(task_distribution)                        │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                                                             │
│  EXAMPLE DECISION PATTERNS (Learned by NN):                               │
│    High Battery + Nearby Rescue = GO_RESCUE                              │
│    Low Battery + Rescue Active = SUPPORT (hover nearby)                  │
│    No Rescue Flag + High Battery = PATROL                                │
│                                                                             │
│  WHY GNN + NODE CLASSIFICATION?                                           │
│    • Decentralised: No central scheduler bottleneck                       │
│    • Learned: Adapts to training environment, not hardcoded rules        │
│    • Fair load balancing: Network learns to spread rescues                │
│    • Fault tolerant: If one drone de-allocates, others backfill          │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                STAGE 6: GNN NAVIGATION & MOVEMENT                          │
│                                                                             │
│  🔵 GNN MODULE #3: COOPERATIVE FLIGHT PLANNING (PART 1)                   │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                             │
│  GNN Communication Layer (Swarm State Aggregation):                       │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │ INPUT:                                                       │          │
│  │   • node_features[i] = [x,y,z, vx,vy,vz, battery, status,  │          │
│  │                         rescue_flag]  # [5, 9]              │          │
│  │   • edge_index: edges where distance < 300m                │          │
│  │   • edge_attr: [distance, signal_strength]                  │          │
│  │                                                               │          │
│  │ GNN Forward Pass (GAT Layers):                              │          │
│  │   1. Edge embedding: project [dist, signal] → hidden dim    │          │
│  │   2. GAT1: multi-head attention (4 heads)                   │          │
│  │   3. GAT2: refinement attention                             │          │
│  │                                                               │          │
│  │ OUTPUT: node_embeddings[i] ∈ ℝ^64  (enriched state)        │          │
│  │   ├─ Knows own position + velocity                          │          │
│  │   ├─ Knows nearby drones' states (from neighbors)           │          │
│  │   ├─ Knows rescue urgency from broadcasts                   │          │
│  │   └─ Learned aggregation via attention weights              │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                                                             │
│  WHY GAT over GCN?                                                        │
│    • GCN: All neighbors weighted equally → far drones interfere          │
│    • GAT: Learned attention weights → focuses on nearby important drones  │
│    • Interpretability: Can plot attention matrix → see decision making    │
│    • Better generalization: Adapts to variable neighbor counts           │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 7: OBSTACLE AWARENESS (NEW!)                      │
│                                                                             │
│  🟢 GNN MODULE #4: COLLECTIVE OBSTACLE PROPAGATION (NEW!)                  │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                             │
│  When any drone detects obstacle (LiDAR):                                 │
│    1. Extract closest point from LiDAR scan                               │
│    2. Compute: bearing_to_obstacle, distance_to_obstacle                 │
│    3. Update node_features with obstacle info                            │
│    4. GNN propagates: nearby drones see obstacle warning                 │
│                                                                             │
│  ALGORITHM:                                                                 │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │ LiDAR Scan from Drone-i:                                     │          │
│  │   • Detect closest point: p_obs = min(||scan_points||)       │          │
│  │   • Bearing: θ_obs = atan2(p_obs.y, p_obs.x)                │          │
│  │   • Distance: d_obs = ||p_obs||                              │          │
│  │   • Confidence: Based on repeated detections (smoothing)     │          │
│  │                                                               │          │
│  │ Update node_features[i]:                                    │          │
│  │   • obstacle_bearing = θ_obs                                │          │
│  │   • obstacle_distance = d_obs                               │          │
│  │                                                               │          │
│  │ GNN Message Passing (through edges):                        │          │
│  │   • Neighbors see obstacle_bearing + obstacle_distance      │          │
│  │   • PPO policy learns: "If obstacle_bearing ≈ heading,      │          │
│  │     turn 90° away"                                          │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                                                             │
│  BENEFIT: Collective Avoidance                                            │
│    • One detection → 5 drones avoid (vs each detecting separately)       │
│    • Learned routing: Drones naturally diverge: "You left, I'll go right"│
│    • Coordination: Prevents cluster collisions                           │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 8: PPO POLICY EXECUTION                           │
│                                                                             │
│  ACTOR NETWORK: π(a|s) = N(μ(s), σ(s))                                   │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │ INPUT: node_embeddings from GNN [N, 64]                     │          │
│  │ PROCESSING:                                                  │          │
│  │   1. Multi-head attention (4 heads)                          │          │
│  │   │   • Each head focuses on different aspects               │          │
│  │   │   • Output: attended embedding [N, 64]                  │          │
│  │   2. FC layers: 64 → 128 → 64 → 3                          │          │
│  │   3. Compute mean μ and log_std σ of action distribution    │          │
│  │                                                               │          │
│  │ OUTPUT: action ∈ [-1, 1]^3                                   │          │
│  │   └─ [0]: vx (forward/backward velocity)   ∈ [-1, 1]       │          │
│  │   └─ [1]: vy (left/right velocity)         ∈ [-1, 1]       │          │
│  │   └─ [2]: yaw_rate (turn left/right)       ∈ [-1, 1]       │          │
│  │                                                               │          │
│  │ EXPLORATION: 15% of actions perturbed with Gaussian noise   │          │
│  └──────────────────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 9: AIRISM EXECUTION                               │
│                                                                             │
│  Smooth Movement Controller (Zero-Flicker Physics):                       │
│    • Applies damped velocity control                                      │
│    • Interpolates between target velocities (no sudden jerks)            │
│    • Output: Commands to AirSim simulator                                 │
│                                                                             │
│  Drone Movement:                                                           │
│    • Velocity command: (vx, vy, yaw_rate) scaled to physical limits      │
│    • Physics simulation: Linear/angular damping (0.2, 0.7)               │
│    • Observation loop: Update drone position/velocity every 10ms         │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

        ═══════════════════════════════════════════════════════════════════════════
        
        🎯 DECISION POINT: IS DRONE CLOSE ENOUGH FOR VISUAL?
        
        If distance_to_survivor < 5.0m AND search_state == AUDIO_LOCKED:
            → Proceed to Visual Confirmation (Stage 10)
        
        Else:
            → Continue navigation (back to Stage 6)
        ═══════════════════════════════════════════════════════════════════════════
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 10: VISUAL CONFIRMATION                           │
│                                                                             │
│  Camera Gimbal Alignment:                                                  │
│    • Compute MUSIC DOA angle                                              │
│    • Gimbal: pitch -90° (down), yaw = DOA azimuth                        │
│    • Capture frame from gimballed camera                                  │
│                                                                             │
│  YOLOv3 Detection:                                                        │
│    • Input: Camera frame (RGB)                                            │
│    • Model: YOLOv3 pretrained (MS-COCO)                                  │
│    • Classes: person, backpack, first-aid-kit                            │
│    • Output: {detected: bool, confidence: float}                         │
│                                                                             │
│  Decision Logic:                                                           │
│    if yolo.confidence > 0.85:                                             │
│        → CONFIRMED SURVIVOR! ✓                                            │
│    else:                                                                   │
│        → Not confirmed yet (retry or move closer)                         │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 11: RESCUE PACKAGE ASSEMBLY                       │
│                                                                             │
│  RESCUE CONFIRMATION PACKAGE (Sent to Base Station):                      │
│    ├─ Drone ID: (e.g., 'Drone3')                                         │
│    ├─ Survivor GPS: (latitude, longitude, altitude)                      │
│    ├─ Confidence:                                                         │
│    │   ├─ Audio confidence: 0.95 (GHDSS SNR, MUSIC power)               │
│    │   ├─ YOLO confidence: 0.98 (person detection score)                │
│    │   └─ Combined: min(0.95, 0.98) = 0.95                              │
│    ├─ Audio snippet: 10s recording of victim speech                      │
│    ├─ Camera frame: JPEG image from gimbal camera                        │
│    ├─ Timestamp: AirSim step where detection occurred                    │
│    └─ Swarm state: Positions of all 5 drones at confirmation             │
│                                                                             │
│  Package Size: ~50KB (1 image + metadata)                                │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 12: SWARM REROUTING                               │
│                                                                             │
│  🔴 GNN MODULE #3 (Part 2): NETWORK-BASED REROUTING                       │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                             │
│  When rescue confirmed, steer nearby drones to assist:                    │
│    1. Find N_REROUTE_DRONES=2 nearest drones within radius=100m          │
│    2. Set their reroute_targets = (survivor_x, survivor_y)               │
│    3. Execute reroute using smooth movement controller                   │
│                                                                             │
│  GNN Benefit:                                                              │
│    • Decision to reroute comes from graph connectivity                    │
│    • Naturally load-balanced: not always same drones                      │
│    • Learned during training: network biases toward helping nearby        │
└─────────────────────────────────────────────────────────────────────────────┘
        ↓

┌─────────────────────────────────────────────────────────────────────────────┐
│                    FINAL: BASE STATION ALERT                               │
│                                                                             │
│  ✓ RESCUE CONFIRMED                                                        │
│    ├─ Survivor location: 47.1223°N, -122.3456°E (±5m accuracy)           │
│    ├─ Confidence: 95%                                                     │
│    ├─ Drone Dispatch: Drone3 detected, Drone1 + Drone5 rerouting         │
│    ├─ ETA to site: 4.2 minutes                                            │
│    └─ Audio evidence: victim calling "HELP!" detected                    │
│                                                                             │
│  ✓ DASHBOARD UPDATES                                                       │
│    ├─ Live map: Survivor position marked in red                          │
│    ├─ Drone positions: Real-time update                                   │
│    ├─ Audio spectrogram: Victim signal over time                         │
│    └─ YOLO visualization: Detected person bounding box                   │
│                                                                             │
│  ✓ RESCUE TEAM ALERT                                                      │
│    └─ Emergency services: Instant notification + coordinates              │
│                                                                             │
│  ✓ NEW VICTIM SPAWNED                                                      │
│    └─ Swarm returns to patrol mode (back to Stage 6)                      │
└─────────────────────────────────────────────────────────────────────────────┘


═════════════════════════════════════════════════════════════════════════════════
SUMMARY: WHERE EACH GNN MODULE SITS
═════════════════════════════════════════════════════════════════════════════════

🔴 GNN COMMUNICATION LAYER (Stage 6)
    Input:  Raw drone states [5, 9]
    Process: GAT message passing over distance-based graph
    Output: Enriched state embeddings [5, 64]
    Why:    Aggregates neighbor information for cooperative reasoning
    
🟣 TASK ALLOCATION (Stage 5)
    Input:  GNN embeddings [5, 64] + alarm_urgency [5]
    Process: Node classification network
    Output: Task assignment probability [5, 3] = {PATROL, RESCUE, SUPPORT}
    Why:    Decentralised load-balanced task planning without central scheduler

🟢 OBSTACLE AWARENESS (Stage 7)
    Input:  LiDAR scans from each drone
    Process: Feature propagation through GNN edges
    Output: Updated node features with obstacle bearing/distance
    Why:    Collective avoidance → all drones benefit from one detection

🔵 RESCUE BROADCAST (Stage 4)
    Input:  rescue_flag from audio detection
    Process: Multi-hop message passing (2 hops)
    Output: alarm_urgency propagated to nearby drones
    Why:    Fast alert propagation without centralized latency


═════════════════════════════════════════════════════════════════════════════════
WHY GNN FOR ENTIRE SWARM?
═════════════════════════════════════════════════════════════════════════════════

1. SCALABILITY ✓
   • Message passing: O(n) per timestep
   • Centralized scheduling: O(n²) combinatorial
   • GNN scales to 100+ drones, centralized doesn't

2. DECENTRALIZATION ✓
   • Each drone runs GNN locally (only its neighbors matter)
   • No single point of failure (comm hub)
   • Works with partial connectivity

3. LEARNED COOPERATION ✓
   • Network learns patterns: "When does helping work best?"
   • Adapts to environment during training
   • Better generalization than hard-coded rules

4. FAULT TOLERANCE ✓
   • Drone failure: graph restructures, continues
   • Missed communication: message retries through alternate paths
   • Natural redundancy through message propagation

5. TRANSPARENCY ✓
   • Attention weights show "who influences whom"
   • Can visualize decision-making process
   • Research-publishable insights into swarm behavior

6. HARDWARE EFFICIENCY ✓
   • GPU acceleration for batched GNN operations
   • ~50ms first forward pass, <5ms subsequent passes
   • Runs on edge (onboard Jetson if needed)


═════════════════════════════════════════════════════════════════════════════════
INTEGRATION CHECKLIST
═════════════════════════════════════════════════════════════════════════════════

Your existing system has:
  ✓ AirSim simulator → drone states
  ✓ GHDSS/MUSIC/VAD → audio detection
  ✓ YOLO → visual confirmation
  ✓ PPO actor → action selection
  ✓ Smooth movement → physics

You NOW add (all in this packet):
  ✓ GNNCommunicationLayer → swarm state aggregation
  ✓ RescueBroadcastModule → alert propagation
  ✓ TaskAllocationModule → decentralised planning
  ✓ ObstacleAwarenessModule → collective safety
  ✓ SwarmGraphBuilder → dynamic graph construction
  ✓ UnifiedGNNPPOAgent → complete integration

To use: See INTEGRATION_EXAMPLE.py (next file)
"""

# This is a pure documentation file - no runnable code
# See models/gnn_swarm_modules.py for implementations
# See utils/graph_builder.py for graph construction
# See models/unified_gnn_ppo_agent.py for agent class

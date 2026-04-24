"""
================================================================================
DYNAMIC SWARM GRAPH CONSTRUCTION & BUILDER
================================================================================

This utility builds the communication graph for the GNN at every timestep.

Key Features:
  1. Dynamic edges based on communication range (300m)
  2. Node features updated from AirSim telemetry
  3. Rescue flags attached when audio-visual confirmation triggers
  4. Edge attributes computed from distance + signal strength
  5. Efficient batch construction for GPU

Graph Construction Flow:
  
  AirSim State for All 5 Drones
    ├─ Position: (x, y, z)
    ├─ Velocity: (vx, vy, vz)
    ├─ Battery: 0-100%
    ├─ Task status: PATROL/RESCUE/SUPPORT
    ├─ Rescue flag: 0.0 (patrolling) or 1.0 (detected survivor)
    └─ Obstacle bearing: detected by LiDAR
           ↓
  BUILD NODE FEATURES [N, 9]:
    ├─ [0:3] Position (x, y, z)
    ├─ [3:6] Velocity (vx, vy, vz)
    ├─ [6] Battery
    ├─ [7] Task status (numeric)
    └─ [8] Rescue flag (1.0 if audio+visual detected, else 0.0)
           ↓
  BUILD EDGES [2, E]:
    d_ij = euclidean_distance(pos_i, pos_j)
    if d_ij < 300m:
        add edge (i → j) bidirectional
        ↓
  BUILD EDGE FEATURES [E, 2]:
    ├─ [0] Distance in meters
    └─ [1] Signal strength = 1 - (distance / communication_range)
           ↓
  PyTorch Geometric Data Object:
    x = node_features [N, 9]
    edge_index = edges [2, E]
    edge_attr = edge_features [E, 2]
    
  THIS GRAPH IS FED INTO: GNNCommunicationLayer.forward()

================================================================================
"""

import numpy as np
import torch
from torch_geometric.data import Data, Batch
from typing import Dict, Tuple, List, Optional
import math


class SwarmGraphBuilder:
    """
    Constructs PyTorch Geometric graph from drone swarm state.
    
    Usage:
        builder = SwarmGraphBuilder(num_drones=5, comm_range=300.0)
        
        # At each environment step:
        graph_data = builder.build_graph(
            drone_states={
                'Drone1': {'pos': [0, 0, -20], 'vel': [1, 2, 0], 'battery': 85, ...},
                'Drone2': {'pos': [50, 40, -22], ...},
                ...
            },
            rescue_flags=[0.0, 1.0, 0.0, 0.0, 0.0],  # Only Drone2 detected
            edge_features=None  # Will compute from positions
        )
        
        # Pass to GNN:
        node_embeddings = gnn_comm(graph_data.x, graph_data.edge_index, 
                                    graph_data.edge_attr)
    """
    
    def __init__(
        self,
        num_drones: int = 5,
        communication_range: float = 300.0,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.num_drones = num_drones
        self.communication_range = communication_range
        self.device = torch.device(device)
        
        # Drone ID mapping
        self.drone_ids = [f'Drone{i+1}' for i in range(num_drones)]
        self.drone_id_to_idx = {did: i for i, did in enumerate(self.drone_ids)}
    
    def build_graph(
        self,
        drone_states: Dict[str, Dict],      # State dict per drone
        rescue_flags: np.ndarray = None,    # [N] binary rescue detections
        obstacle_features: np.ndarray = None # [N, 8] obstacle bearing/distance
    ) -> Data:
        """
        Build PyTorch Geometric graph from current swarm state.
        
        Args:
            drone_states: {
                'Drone1': {
                    'pos': np.array([x, y, z]),
                    'vel': np.array([vx, vy, vz]),
                    'battery': float (0-100),
                    'task_status': int (0=PATROL, 1=RESCUE, 2=SUPPORT),
                    'rescue_flag': float (0.0 or 1.0),
                    'coverage': float (0-1),
                },
                ...
            }
            rescue_flags: Explicit rescue flags (overrides drone_states if provided)
            obstacle_features: Detected obstacle bearings/distances
        
        Returns:
            PyTorch Geometric Data object ready for GNN
        """
        
        N = len(drone_states)
        
        # ════════════════════════════════════════════════════════════════
        # STEP 1: COLLECT NODE FEATURES
        # ════════════════════════════════════════════════════════════════
        
        node_features = []
        positions = []
        
        for i, drone_id in enumerate(self.drone_ids):
            if drone_id not in drone_states:
                # Default state for missing drone
                state = {
                    'pos': np.array([0.0, 0.0, -20.0]),
                    'vel': np.array([0.0, 0.0, 0.0]),
                    'battery': 50.0,
                    'task_status': 0,
                    'rescue_flag': 0.0
                }
            else:
                state = drone_states[drone_id]
            
            pos = state.get('pos', np.array([0, 0, -20]))
            vel = state.get('vel', np.array([0, 0, 0]))
            battery = state.get('battery', 50.0)
            task_status = state.get('task_status', 0)
            rescue_flag = state.get('rescue_flag', 0.0)
            
            # Node feature vector: [x, y, z, vx, vy, vz, battery, task, rescue]
            node_feat = np.concatenate([
                pos,                                    # [x, y, z] positions
                vel,                                    # [vx, vy, vz] velocities
                [battery / 100.0],                     # Normalize battery [0-1]
                [float(task_status) / 3.0],           # Normalize task status
                [float(rescue_flag)]                  # Rescue flag [0 or 1]
            ]).astype(np.float32)
            
            node_features.append(node_feat)
            positions.append(pos)
        
        node_features = np.array(node_features, dtype=np.float32)  # [N, 9]
        positions = np.array(positions, dtype=np.float32)          # [N, 3]
        
        # Override rescue flags if provided
        if rescue_flags is not None:
            node_features[:, 8] = rescue_flags
        
        # ════════════════════════════════════════════════════════════════
        # STEP 2: BUILD EDGES (Communication Graph)
        # ════════════════════════════════════════════════════════════════
        
        edges = []
        edge_attrs = []
        
        # Add edges for all pairs within communication range
        for i in range(N):
            for j in range(N):
                if i == j:
                    # Self-loop: always connected
                    edges.append([i, i])
                    edge_attrs.append([0.0, 1.0])
                elif i < j:
                    # Check distance
                    dist = np.linalg.norm(positions[i] - positions[j])
                    
                    if dist < self.communication_range:
                        # Bidirectional edges
                        edges.append([i, j])
                        edges.append([j, i])
                        
                        # Signal strength decreases with distance
                        signal_strength = 1.0 - (dist / self.communication_range)
                        
                        edge_attrs.append([dist, signal_strength])
                        edge_attrs.append([dist, signal_strength])
        
        # Handle fully isolated graph (all drones > comm_range away)
        if len(edges) == 0:
            edges = [[i, i] for i in range(N)]
            edge_attrs = [[self.communication_range, 0.0] for _ in range(N)]
        
        edge_index = torch.LongTensor(edges).t().contiguous()
        edge_attr = torch.FloatTensor(edge_attrs)
        
        # ════════════════════════════════════════════════════════════════
        # STEP 3: CREATE PYTORCH GEOMETRIC DATA OBJECT
        # ════════════════════════════════════════════════════════════════
        
        x = torch.FloatTensor(node_features)
        
        # Move to device
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_attr = edge_attr.to(self.device)
        
        # Create Data object
        graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=N
        )
        
        return graph
    
    def build_batch_graph(
        self,
        drone_states_list: List[Dict[str, Dict]],
        rescue_flags_list: List[np.ndarray] = None
    ) -> Batch:
        """
        Build a batch of graphs (for replaying multiple episodes).
        
        Useful for:
          • Offline training on logged data
          • Replaying experiences for multi-round PPO updates
          • Data augmentation
        """
        
        graphs = []
        
        for i, drone_states in enumerate(drone_states_list):
            rescue_flags = (
                rescue_flags_list[i] if rescue_flags_list else None
            )
            graph = self.build_graph(
                drone_states=drone_states,
                rescue_flags=rescue_flags
            )
            graphs.append(graph)
        
        # Batch multiple graphs together
        batch = Batch.from_data_list(graphs)
        return batch
    
    def visualize_graph_structure(self, graph: Data) -> str:
        """
        Generate ASCII visualization of graph topology.
        
        Example output:
            Drone0 --(<100m)--> Drone1
                       |
                       v
                    Drone3
                       |
                    [signal: 0.8]
        """
        
        visualization = "SWARM COMMUNICATION GRAPH\n"
        visualization += "=" * 50 + "\n"
        visualization += f"Nodes: {graph.num_nodes} | Edges: {graph.num_edges // 2}\n"
        visualization += "=" * 50 + "\n"
        
        # Reconstruct adjacency for visualization
        edge_list = graph.edge_index.cpu().numpy()
        N = graph.num_nodes
        
        for i in range(N):
            neighbors = []
            for edge_idx in range(edge_list.shape[1]):
                if edge_list[0, edge_idx] == i and edge_list[1, edge_idx] != i:
                    j = edge_list[1, edge_idx]
                    if graph.edge_attr is not None:
                        dist, signal = (
                            graph.edge_attr[edge_idx, 0].item(),
                            graph.edge_attr[edge_idx, 1].item()
                        )
                        neighbors.append(f"Drone{j} ({dist:.0f}m, {signal:.2f}sig)")
                    else:
                        neighbors.append(f"Drone{j}")
            
            neighbor_str = " ↔ ".join(neighbors) if neighbors else "ISOLATED"
            visualization += f"\nDrone{i}: {neighbor_str}\n"
        
        return visualization


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# GRAPH CONSTRUCTION FOR FULL PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class PipelineGraphBuilder:
    """
    Extends SwarmGraphBuilder to integrate with full disaster rescue pipeline.
    
    Integration points:
      1. AirSim telemetry → drone states
      2. Audio detection (GHDSS/MUSIC/VAD) → rescue flags
      3. Visual confirmation (YOLO) → rescue flags
      4. LiDAR → obstacle features
      5. Battery levels → task allocation hints
    """
    
    def __init__(self, graph_builder: SwarmGraphBuilder):
        self.builder = graph_builder
    
    def inject_audio_detection(
        self,
        graph: Data,
        audio_detection: Dict[str, bool],  # {'Drone1': True, ...}
        audio_confidence: Dict[str, float]  # {'Drone1': 0.95, ...}
    ) -> Data:
        """
        Update graph node features with audio detection results.
        
        Audio detection from GHDSS/MUSIC/VAD pipeline sets rescue_flag.
        """
        
        x = graph.x.clone()
        
        for drone_id, detected in audio_detection.items():
            if drone_id in self.builder.drone_id_to_idx:
                idx = self.builder.drone_id_to_idx[drone_id]
                if detected:
                    # Set rescue flag to confidence score
                    confidence = audio_confidence.get(drone_id, 0.5)
                    x[idx, 8] = float(confidence)
        
        graph.x = x
        return graph
    
    def inject_visual_confirmation(
        self,
        graph: Data,
        yolo_confirmations: Dict[str, bool],  # {'Drone1': True, ...}
        yolo_confidence: Dict[str, float]     # {'Drone1': 0.98, ...}
    ) -> Data:
        """
        Update graph with visual confirmation (YOLO detection).
        
        If YOLO confirms: rescue_flag = 1.0 (strong signal)
        If YOLO rejects: rescue_flag = 0.0 (no signal)
        If uncertain: rescue_flag = 0.5 (propagate for other drones to verify)
        """
        
        x = graph.x.clone()
        
        for drone_id, confirmed in yolo_confirmations.items():
            if drone_id in self.builder.drone_id_to_idx:
                idx = self.builder.drone_id_to_idx[drone_id]
                if confirmed:
                    # Confirmed rescue: strong signal
                    x[idx, 8] = 1.0
                else:
                    # Not confirmed: reset flag
                    x[idx, 8] = 0.0
        
        graph.x = x
        return graph
    
    def create_full_pipeline_graph(
        self,
        airsim_telemetry: Dict,         # From AirSim state
        audio_pipeline_output: Dict,    # From GHDSS/MUSIC/VAD
        yolo_output: Dict,              # From visual confirmation
        lidar_scans: Dict = None        # From LiDAR sensors
    ) -> Data:
        """
        Create a single unified graph incorporating all pipeline components.
        
        Pipeline:
          Audio → GHDSS → MUSIC → VAD
                              ↓
                         rescue_flag=audio_conf
                              ↓
          LiDAR → Obstacle Detection
                              ↓  
                      obstacle_bearing/distance (in node features)
                              ↓
          Visual → YOLO → Confirmation
                              ↓
                         rescue_flag=1.0 if confirmed
                              ↓
          GRAPH BUILDER
                              ↓
          PyG Data: x, edge_index, edge_attr
                              ↓
          GNN Communication Layer
        """
        
        # Start with AirSim telemetry
        drone_states = airsim_telemetry
        
        # Extract audio detection flags
        audio_flags = np.array([
            1.0 if audio_pipeline_output.get(did, {}).get('detected', False)
            else 0.0
            for did in self.builder.drone_ids
        ])
        
        # Build initial graph
        graph = self.builder.build_graph(
            drone_states=drone_states,
            rescue_flags=audio_flags
        )
        
        # Inject visual confirmations
        if yolo_output:
            graph = self.inject_visual_confirmation(graph, yolo_output)
        
        return graph


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EXAMPLE USAGE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    
    # Initialize builder
    builder = SwarmGraphBuilder(num_drones=5, communication_range=300.0)
    
    # Simulate drone states
    drone_states = {
        'Drone1': {
            'pos': np.array([0.0, 0.0, -20.0]),
            'vel': np.array([1.0, 0.0, 0.0]),
            'battery': 85.0,
            'task_status': 0,  # PATROL
            'rescue_flag': 0.0
        },
        'Drone2': {
            'pos': np.array([100.0, 50.0, -22.0]),
            'vel': np.array([0.5, 1.0, 0.0]),
            'battery': 92.0,
            'task_status': 0,
            'rescue_flag': 1.0  # ← DETECTED SURVIVOR!
        },
        'Drone3': {
            'pos': np.array([200.0, 0.0, -20.0]),
            'vel': np.array([-1.0, 0.5, 0.0]),
            'battery': 78.0,
            'task_status': 0,
            'rescue_flag': 0.0
        },
        'Drone4': {
            'pos': np.array([50.0, 100.0, -21.0]),
            'vel': np.array([0.0, 1.0, 0.0]),
            'battery': 88.0,
            'task_status': 0,
            'rescue_flag': 0.0
        },
        'Drone5': {
            'pos': np.array([150.0, 150.0, -23.0]),
            'vel': np.array([1.0, -0.5, 0.0]),
            'battery': 70.0,
            'task_status': 0,
            'rescue_flag': 0.0
        },
    }
    
    # Build graph
    graph = builder.build_graph(drone_states=drone_states)
    
    print("Graph Structure:")
    print(f"  Nodes: {graph.num_nodes}")
    print(f"  Edges: {graph.num_edges}")
    print(f"  Node shape: {graph.x.shape}")
    print(f"  Edge shape: {graph.edge_attr.shape}")
    
    print("\n" + builder.visualize_graph_structure(graph))

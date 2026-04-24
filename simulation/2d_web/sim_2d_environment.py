"""
2D Drone Swarm Simulation Environment
Shows GNN communication, PPO policy, and rescue operations in 2D
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Dict

@dataclass
class DroneState:
    """Individual drone state"""
    id: str
    pos: np.ndarray  # [x, y]
    vel: np.ndarray  # [vx, vy]
    battery: float   # [0, 1]
    search_state: float  # [0, 1]
    rescued_count: int
    in_rescue: bool


class Sim2DEnvironment:
    """2D Multi-drone disaster rescue simulation"""
    
    def __init__(self, num_drones=5, grid_size=1000, comm_range=300):
        self.num_drones = num_drones
        self.grid_size = grid_size
        self.comm_range = comm_range
        self.step_count = 0
        self.total_rescues = 0
        
        # Rescue sites (random locations)
        self.num_rescue_sites = 3
        self.rescue_sites = [
            np.array([np.random.rand() * grid_size, np.random.rand() * grid_size])
            for _ in range(self.num_rescue_sites)
        ]
        self.rescue_site_rewards = [100.0] * self.num_rescue_sites
        
        # Initialize drones
        self.drones: Dict[str, DroneState] = {}
        for i in range(num_drones):
            drone_id = f"Drone{i+1}"
            self.drones[drone_id] = DroneState(
                id=drone_id,
                pos=np.array([np.random.rand() * grid_size, np.random.rand() * grid_size]),
                vel=np.array([0.0, 0.0]),
                battery=1.0,
                search_state=0.0,
                rescued_count=0,
                in_rescue=False
            )
        
        # Graph connectivity (for GNN visualization)
        self.graph_edges = []
        self.attention_weights = {}
    
    def reset(self):
        """Reset simulation to initial state"""
        self.step_count = 0
        self.total_rescues = 0
        self.rescue_site_rewards = [100.0] * self.num_rescue_sites
        
        for drone_id, drone in self.drones.items():
            drone.pos = np.array([np.random.rand() * self.grid_size, 
                                  np.random.rand() * self.grid_size])
            drone.vel = np.array([0.0, 0.0])
            drone.battery = 1.0
            drone.search_state = 0.0
            drone.rescued_count = 0
            drone.in_rescue = False
        
        return self._get_observations()
    
    def step(self, actions: Dict[str, np.ndarray]) -> Tuple[dict, float, bool, dict]:
        """
        Execute one simulation step
        
        Args:
            actions: {drone_id: [vx, vy, yaw_rate]}
        
        Returns:
            obs, reward, done, info
        """
        self.step_count += 1
        total_reward = 0.0
        
        # Update drone positions based on actions
        for drone_id, action in actions.items():
            drone = self.drones[drone_id]
            
            # Apply velocity command (clamped)
            vx, vy, _ = np.clip(action, -1, 1)
            drone.vel = np.array([vx * 20, vy * 20])  # Scale to pixels/step
            
            # Update position
            drone.pos = np.clip(drone.pos + drone.vel, 0, self.grid_size)
            
            # Battery drain
            drone.battery = max(0, drone.battery - 0.001)
            
            # Search for rescue sites nearby
            for site_idx, site in enumerate(self.rescue_sites):
                dist = np.linalg.norm(drone.pos - site)
                if dist < 50:  # Detection range
                    drone.search_state = min(1.0, drone.search_state + 0.1)
                    
                    # Rescue found
                    if drone.search_state > 0.9 and self.rescue_site_rewards[site_idx] > 0:
                        drone.rescued_count += 1
                        self.total_rescues += 1
                        total_reward += self.rescue_site_rewards[site_idx]
                        self.rescue_site_rewards[site_idx] = 0  # Site exhausted
                        drone.search_state = 0.0
        
        # Update graph connectivity (GNN)
        self._update_communication_graph()
        
        # Reward shaping
        total_reward += np.mean([d.battery for d in self.drones.values()]) * 0.1
        total_reward -= 0.1  # Step penalty
        
        done = self.step_count >= 800
        obs = self._get_observations()
        
        info = {
            'total_rescues': self.total_rescues,
            'avg_battery': np.mean([d.battery for d in self.drones.values()]),
            'step': self.step_count,
            'graph_edges': len(self.graph_edges)
        }
        
        return obs, total_reward, done, info
    
    def _update_communication_graph(self):
        """Update GNN communication graph based on distance"""
        self.graph_edges = []
        drone_list = list(self.drones.values())
        
        for i in range(len(drone_list)):
            for j in range(i+1, len(drone_list)):
                dist = np.linalg.norm(drone_list[i].pos - drone_list[j].pos)
                if dist < self.comm_range:
                    # Edge weight represents signal strength
                    weight = 1.0 - (dist / self.comm_range)
                    self.graph_edges.append({
                        'from': i,
                        'to': j,
                        'weight': weight
                    })
    
    def _get_observations(self) -> np.ndarray:
        """Get observations as [num_drones, obs_dim=9]"""
        obs = []
        for drone in self.drones.values():
            # 9D observation vector (compatible with GNN)
            drone_obs = np.concatenate([
                drone.pos / self.grid_size,  # Normalized position [2]
                drone.vel / 20,               # Normalized velocity [2]
                [drone.battery],              # Battery [1]
                [drone.search_state],         # Search state [1]
                [0.0],                        # DOA angle placeholder [1]
                [0.0, 0.0, 0.0]              # Lidar readings (left, center, right) [3]
            ])
            obs.append(drone_obs)
        
        return np.array(obs, dtype=np.float32)
    
    def get_graph_data(self) -> Dict:
        """Get graph structure for GNN visualization"""
        drone_positions = np.array([d.pos for d in self.drones.values()])
        return {
            'positions': drone_positions,
            'edges': self.graph_edges,
            'num_nodes': self.num_drones,
            'rescue_sites': self.rescue_sites
        }
    
    def get_drone_data(self) -> List[Dict]:
        """Get detailed drone data for GUI"""
        data = []
        for i, drone in enumerate(self.drones.values()):
            data.append({
                'id': drone.id,
                'pos': drone.pos.copy(),
                'vel': drone.vel.copy(),
                'battery': drone.battery,
                'search_state': drone.search_state,
                'rescued_count': drone.rescued_count,
                'in_rescue': drone.in_rescue
            })
        return data

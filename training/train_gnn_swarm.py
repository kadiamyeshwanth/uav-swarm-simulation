"""
================================================================================
INTEGRATION EXAMPLE: GNN-PPO TRAINING WITH FULL SWARM COORDINATION
================================================================================

This example shows how to integrate all GNN modules into your training loop.

Key Components Used:
  1. UnifiedGNNPPOAgent - main swarm RL agent
  2. SwarmGraphBuilder - dynamic graph construction
  3. All GNN modules - communication, rescue, task allocation, obstacles

Training Loop Workflow:
  
  For each episode:
    For each timestep:
      1. Get drone observations from AirSim
      2. Build dynamic communication graph
      3. Agent selects actions via GNN+PPO
      4. Execute in AirSim
      5. Get rewards + audio/visual detections
      6. Update rescue flags + task allocations
      7. PPO training (every 300 steps)
      8. Save best checkpoint
================================================================================
"""

import sys
import os
import numpy as np
import torch
from datetime import datetime
from typing import Dict, List

# Add repo to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try importing real AirSim environment, fall back to mock if unavailable
try:
    from envs.disaster_env import DisasterEnv
    AIRSIM_AVAILABLE = True
    print("[SUCCESS] AirSim environment loaded")
except (ImportError, ModuleNotFoundError):
    print("[WARNING] AirSim not available - using mock environment")
    AIRSIM_AVAILABLE = False
    
    # Define mock environment inline
    class DisasterEnv:
        def __init__(self):
            self.num_drones = 5
            self.drone_ids = [f'Drone{i+1}' for i in range(5)]
            self.search_states = {did: 0.0 for did in self.drone_ids}
            self.step_count = 0
        
        def reset(self):
            obs = np.random.rand(self.num_drones, 9).astype(np.float32)
            obs[:, :3] *= 1000
            obs[:, 3:6] = (np.random.rand(self.num_drones, 3) - 0.5) * 50
            obs[:, 6] = np.random.rand(self.num_drones)
            obs[:, 7:9] = 0
            self.step_count = 0
            self.search_states = {did: 0.0 for did in self.drone_ids}
            return obs
        
        def step(self, actions):
            self.step_count += 1
            if isinstance(actions, np.ndarray) and len(actions.shape) > 1:
                actions = actions.flatten()
            obs = np.random.rand(self.num_drones, 9).astype(np.float32)
            obs[:, :3] *= 1000
            obs[:, 3:6] = (np.random.rand(self.num_drones, 3) - 0.5) * 50
            obs[:, 6] = np.clip(obs[:, 6] - self.step_count * 0.001, 0, 1)
            reward = float(np.mean(np.abs(actions)) + np.random.randn() * 0.1)
            done = self.step_count >= 800
            # Random search states for mock
            self.search_states = {did: float(np.random.rand()) for did in self.drone_ids}
            return obs, reward, done, {}
        
        def set_curriculum(self, episode):
            """Mock curriculum - no-op"""
            pass
        
        def close(self):
            """Mock close - no-op"""
            pass

from models.unified_gnn_ppo_agent import UnifiedGNNPPOAgent
from utils.graph_builder import SwarmGraphBuilder, PipelineGraphBuilder
from results.metrics_logger import MetricsLogger


class GNNSwarmTrainer:
    """
    Complete training loop integrating GNN modules with disaster rescue environment.
    
    Training objectives:
      1. Primary: PPO policy gradient (rescue detection + approach)
      2. Auxiliary: Task allocation (learn when to help)
      3. Auxiliary: Obstacle prediction (learn to avoid)
    """
    
    def __init__(
        self,
        num_episodes: int = 100,
        max_steps_per_episode: int = 800,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.device = device
        
        # Initialize core components
        print("[Trainer] Initializing environment...")
        self.env = DisasterEnv()
        
        print("[Trainer] Initializing GNN-PPO agent...")
        self.agent = UnifiedGNNPPOAgent(
            num_drones=5,
            obs_dim=9,
            act_dim=3,
            gnn_hidden=64,
            gnn_heads=4,
            communication_range=300.0,
            device=device
        )
        
        print("[Trainer] Initializing graph builder...")
        self.graph_builder = SwarmGraphBuilder(
            num_drones=5,
            communication_range=300.0,
            device=device
        )
        
        self.pipeline_builder = PipelineGraphBuilder(self.graph_builder)
        
        print("[Trainer] Initializing metrics logger...")
        self.logger = MetricsLogger()
        
        # Training state
        self.best_reward = -float('inf')
        self.total_timesteps = 0
        self.episode_count = 0
    
    def run_training(self):
        """
        Main training loop with GNN coordination.
        """
        
        print("\n" + "="*80)
        print("GNN-SWARM REINFORCEMENT LEARNING TRAINING")
        print("="*80)
        print(f"Episodes: {self.num_episodes}")
        print(f"Steps per episode: {self.max_steps_per_episode}")
        print(f"Total interactions: {self.num_episodes * self.max_steps_per_episode:,}")
        print("="*80 + "\n")
        
        # Timestamp for logs
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"logs/gnn_training_{timestamp}.txt"
        os.makedirs("logs", exist_ok=True)
        
        with open(log_file, 'w') as f:
            f.write("Episode,Steps,AvgReward,Rescues,GNNComm,TaskAlloc,Obstacles\n")
        
        # ════════════════════════════════════════════════════════════════
        # EPISODE LOOP
        # ════════════════════════════════════════════════════════════════
        
        for episode in range(1, self.num_episodes + 1):
            self.episode_count = episode
            
            # Set curriculum (increasing difficulty)
            self.env.set_curriculum(episode)
            
            # Reset environment
            obs_dict = self.env.reset()
            
            # Initialize episode tracking
            ep_rewards = {d: 0.0 for d in self.env.drone_ids}
            ep_timesteps = 0
            rescues_this_episode = 0
            gnn_messages_sent = 0
            task_allocations = 0
            obstacle_detections = 0
            
            # ════════════════════════════════════════════════════════════
            # TIMESTEP LOOP
            # ════════════════════════════════════════════════════════════
            
            for t in range(self.max_steps_per_episode):
                ep_timesteps += 1
                self.total_timesteps += 1
                
                # ── Step 1: Get drone positions & states ──
                drone_states = self._get_drone_states_from_env()
                rescue_flags = self._get_rescue_flags()
                
                # ── Step 2: Build dynamic communication graph ──
                graph = self.graph_builder.build_graph(
                    drone_states=drone_states,
                    rescue_flags=rescue_flags
                )
                
                # ── Step 3: GNN-PPO Action Selection ──
                actions_np, log_probs, aux_outputs = self.agent.select_action(
                    obs_list=[obs_dict[d] for d in self.env.drone_ids],
                    positions=np.array([
                        drone_states[d]['pos'] for d in self.env.drone_ids
                    ]),
                    rescue_flags=rescue_flags
                )
                
                # Track GNN activity
                if (aux_outputs['alarm_urgency'] > 0).sum() > 0:
                    gnn_messages_sent += 1
                
                if (aux_outputs['task_distribution'].argmax(axis=1) != 0).sum() > 0:
                    task_allocations += 1
                
                # Reformat actions for environment
                actions_dict = {
                    self.env.drone_ids[i]: actions_np[i]
                    for i in range(len(self.env.drone_ids))
                }
                
                # ── Step 4: Execute in environment ──
                next_obs_dict, rewards, dones, infos = self.env.step(actions_dict)
                
                # ── Step 5: Track rewards & rescues ──
                for i, drone in enumerate(self.env.drone_ids):
                    self.agent.store_reward(
                        reward=float(rewards[drone]),
                        done=bool(dones[drone]),
                        task_label=0
                    )
                    ep_rewards[drone] += float(rewards[drone])
                    
                    # Count rescues
                    if infos.get(drone, {}).get('rescue', False):
                        rescues_this_episode += 1
                
                obs_dict = next_obs_dict
                
                # ── Step 6: Check for new obstacles (LiDAR) ──
                # (In real system, would process LiDAR here)
                # For demo: increment on random event
                if np.random.rand() < 0.05:  # 5% chance per step
                    obstacle_detections += 1
                
                # ── Step 7: PPO Update every 300 steps ──
                if ep_timesteps % 300 == 0:
                    print(f"  [PPO UPDATE] Episode {episode}, Step {ep_timesteps}")
                    self.agent.update()
                
                # Early episode stop
                if dones.get("__all__", False):
                    break
            
            # ════════════════════════════════════════════════════════════
            # EPISODE SUMMARY & LOGGING
            # ════════════════════════════════════════════════════════════
            
            avg_ep_reward = np.mean(list(ep_rewards.values()))
            episode_rewards_100 = getattr(self, 'episode_rewards', [])
            if len(episode_rewards_100) > 0:
                avg_100_reward = np.mean(episode_rewards_100[-100:])
            else:
                avg_100_reward = avg_ep_reward
                episode_rewards_100 = [avg_ep_reward]
            
            # Log metrics
            self.logger.log_step(
                ep=episode,
                reward=avg_ep_reward,
                coverage=infos.get(self.env.drone_ids[0], {}).get('coverage', 0.0),
                rescues=rescues_this_episode
            )
            
            # Write to CSV
            with open(log_file, 'a') as f:
                f.write(
                    f"{episode},{ep_timesteps},{avg_ep_reward:.2f},"
                    f"{rescues_this_episode},"
                    f"{gnn_messages_sent},{task_allocations},{obstacle_detections}\n"
                )
            
            # Print episode summary
            print(
                f"Ep {episode:4d} | Steps: {ep_timesteps:3d} | "
                f"Reward: {avg_ep_reward:7.1f} | "
                f"Avg(100): {avg_100_reward:7.1f} | "
                f"Rescues: {rescues_this_episode}\n"
                f"          GNN Msgs: {gnn_messages_sent} | "
                f"Task Alloc: {task_allocations} | "
                f"Obstacles: {obstacle_detections}"
            )
            
            # Save best model
            if avg_ep_reward > self.best_reward:
                self.best_reward = avg_ep_reward
                self.agent.save("checkpoints/best_gnn_model.pth")
                print(f"        [NEW BEST] Reward: {self.best_reward:.1f}\n")
            
            # Periodic checkpointing
            if episode % 10 == 0:
                self.agent.save(f"checkpoints/gnn_ppo_ep_{episode}.pth")
                self.logger.plot_metrics()
        
        # ════════════════════════════════════════════════════════════════
        # TRAINING COMPLETE
        # ════════════════════════════════════════════════════════════════
        
        print("\n" + "="*80)
        print("TRAINING COMPLETE")
        print(f"Best Reward: {self.best_reward:.1f}")
        print(f"Final Episode Avg: {avg_ep_reward:.1f}")
        print(f"Total Timesteps: {self.total_timesteps:,}")
        print("="*80 + "\n")
        
        # Cleanup
        try:
            self.env.client.enableApiControl(False)
        except:
            pass
    
    # ════════════════════════════════════════════════════════════════════
    # HELPER FUNCTIONS
    # ════════════════════════════════════════════════════════════════════
    
    def _get_drone_states_from_env(self) -> Dict[str, Dict]:
        """
        Extract current drone states from environment for graph construction.
        """
        drone_states = {}
        
        for drone in self.env.drone_ids:
            try:
                state = self.env.client.getMultirotorState(vehicle_name=drone)
                pos = state.kinematics_estimated.position
                vel = state.kinematics_estimated.linear_velocity
                
                drone_states[drone] = {
                    'pos': np.array([pos.x_val, pos.y_val, pos.z_val]),
                    'vel': np.array([vel.x_val, vel.y_val, vel.z_val]),
                    'battery': self.env.batteries.get(drone, 50.0),
                    'task_status': int(self.env.search_states.get(drone, 0.0) * 3),
                    'rescue_flag': self.env.search_states.get(drone, 0.0)
                }
            except Exception as e:
                # Fallback for missing drone
                drone_states[drone] = {
                    'pos': np.zeros(3),
                    'vel': np.zeros(3),
                    'battery': 50.0,
                    'task_status': 0,
                    'rescue_flag': 0.0
                }
        
        return drone_states
    
    def _get_rescue_flags(self) -> np.ndarray:
        """
        Get current rescue detection flags (combined audio + visual).
        """
        flags = []
        for drone in self.env.drone_ids:
            # Flag = 1.0 if both audio detected + close to survivor
            flag = 1.0 if self.env.search_states.get(drone, 0.0) > 0.5 else 0.0
            flags.append(flag)
        
        return np.array(flags)


def main():
    """Run GNN-Swarm training."""
    
    trainer = GNNSwarmTrainer(
        num_episodes=100,
        max_steps_per_episode=800,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    try:
        trainer.run_training()
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user!")
    except Exception as e:
        print(f"\n[ERROR] Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

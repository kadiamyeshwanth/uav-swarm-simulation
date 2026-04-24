"""
Professional 2D Simulation GUI
Visualizes GNN communication, PPO policy, and rescue operations
Uses Pygame for real-time rendering
"""

import pygame
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg


@dataclass
class Color:
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    BLUE = (50, 150, 255)
    RED = (255, 50, 50)
    GREEN = (50, 255, 50)
    YELLOW = (255, 255, 50)
    ORANGE = (255, 165, 0)
    PURPLE = (200, 50, 255)
    GRAY = (150, 150, 150)


class SimulationGUI:
    """Professional GUI for 2D drone swarm simulation"""
    
    def __init__(self, env, agent, width=1600, height=900):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("GNN+PPO Swarm Rescue Simulation")
        
        self.env = env
        self.agent = agent
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.Font(None, 20)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_large = pygame.font.Font(None, 36)
        
        # Layout
        self.sim_width = 900
        self.info_width = 700
        self.padding = 10
        
        # Scaling
        self.scale_x = self.sim_width / env.grid_size
        self.scale_y = (height - 40) / env.grid_size
        
        # History
        self.episode_rewards = []
        self.episode_rescues = []
        self.running = True
    
    def draw_simulation_area(self):
        """Draw main 2D simulation canvas"""
        # Background
        pygame.draw.rect(self.screen, Color.WHITE, 
                        (0, 0, self.sim_width, self.height))
        
        # Border
        pygame.draw.rect(self.screen, Color.BLACK, 
                        (0, 0, self.sim_width, self.height), 3)
        
        # Draw rescue sites
        graph_data = self.env.get_graph_data()
        for site in graph_data['rescue_sites']:
            x, y = int(site[0] * self.scale_x), int(site[1] * self.scale_y)
            pygame.draw.circle(self.screen, Color.RED, (x, y), 15)
            pygame.draw.circle(self.screen, Color.YELLOW, (x, y), 12)
        
        # Draw communication graph (GNN)
        drone_data = self.env.get_drone_data()
        drone_positions = np.array([d['pos'] for d in drone_data])
        
        for edge in graph_data['edges']:
            i, j = edge['from'], edge['to']
            p1 = drone_positions[i]
            p2 = drone_positions[j]
            
            x1, y1 = int(p1[0] * self.scale_x), int(p1[1] * self.scale_y)
            x2, y2 = int(p2[0] * self.scale_x), int(p2[1] * self.scale_y)
            
            # Line thickness based on attention weight
            thickness = max(1, int(edge['weight'] * 3))
            pygame.draw.line(self.screen, Color.PURPLE, (x1, y1), (x2, y2), thickness)
        
        # Draw drones
        for i, drone in enumerate(drone_data):
            x = int(drone['pos'][0] * self.scale_x)
            y = int(drone['pos'][1] * self.scale_y)
            
            # Color based on battery level
            battery = drone['battery']
            if battery > 0.5:
                color = Color.GREEN
            elif battery > 0.2:
                color = Color.YELLOW
            else:
                color = Color.RED
            
            # Draw drone
            pygame.draw.circle(self.screen, color, (x, y), 10)
            
            # Label
            label = self.font_small.render(str(i+1), True, Color.BLACK)
            self.screen.blit(label, (x-5, y-5))
            
            # Velocity vector
            if np.linalg.norm(drone['vel']) > 0.1:
                vel_scale = 20
                vx, vy = drone['vel'] * vel_scale
                pygame.draw.line(self.screen, color, (x, y), 
                               (int(x+vx), int(y+vy)), 2)
    
    def draw_info_panel(self):
        """Draw information and metrics panel"""
        panel_x = self.sim_width + self.padding
        panel_y = 0
        
        # Background
        pygame.draw.rect(self.screen, Color.GRAY, 
                        (panel_x, panel_y, self.info_width, self.height))
        pygame.draw.rect(self.screen, Color.BLACK, 
                        (panel_x, panel_y, self.info_width, self.height), 2)
        
        y_offset = 20
        line_height = 25
        
        # Title
        title = self.font_large.render("GNN+PPO Analysis", True, Color.BLACK)
        self.screen.blit(title, (panel_x + 15, y_offset))
        y_offset += 40
        
        # --- GNN Information ---
        gnn_title = self.font_medium.render("GNN Communication:", True, Color.BLUE)
        self.screen.blit(gnn_title, (panel_x + 15, y_offset))
        y_offset += 30
        
        graph_data = self.env.get_graph_data()
        stats = [
            f"  Connected Edges: {len(graph_data['edges'])}",
            f"  Max Edges: {self.env.num_drones * (self.env.num_drones-1) // 2}",
            f"  Comm Range: {self.env.comm_range}m",
        ]
        for stat in stats:
            text = self.font_small.render(stat, True, Color.BLACK)
            self.screen.blit(text, (panel_x + 15, y_offset))
            y_offset += line_height
        
        y_offset += 10
        
        # --- PPO Policy ---
        ppo_title = self.font_medium.render("PPO Policy:", True, Color.PURPLE)
        self.screen.blit(ppo_title, (panel_x + 15, y_offset))
        y_offset += 30
        
        drone_data = self.env.get_drone_data()
        avg_battery = np.mean([d['battery'] for d in drone_data])
        total_search = np.mean([d['search_state'] for d in drone_data])
        
        ppo_stats = [
            f"  Avg Battery: {avg_battery:.2%}",
            f"  Avg Search State: {total_search:.2%}",
            f"  Drones Rescued: {sum(d['rescued_count'] for d in drone_data)}",
        ]
        for stat in ppo_stats:
            text = self.font_small.render(stat, True, Color.BLACK)
            self.screen.blit(text, (panel_x + 15, y_offset))
            y_offset += line_height
        
        y_offset += 10
        
        # --- Simulation Status ---
        status_title = self.font_medium.render("Simulation:", True, Color.ORANGE)
        self.screen.blit(status_title, (panel_x + 15, y_offset))
        y_offset += 30
        
        status = [
            f"  Step: {self.env.step_count}",
            f"  Total Rescues: {self.env.total_rescues}",
            f"  Episode Reward: {self.episode_rewards[-1] if self.episode_rewards else 0:.1f}",
        ]
        for stat in status:
            text = self.font_small.render(stat, True, Color.BLACK)
            self.screen.blit(text, (panel_x + 15, y_offset))
            y_offset += line_height
        
        y_offset += 10
        
        # --- Individual Drone Status ---
        drone_title = self.font_medium.render("Drones:", True, Color.GREEN)
        self.screen.blit(drone_title, (panel_x + 15, y_offset))
        y_offset += 25
        
        for i, drone in enumerate(drone_data):
            drone_text = f"  {drone['id']}: Bat:{drone['battery']:.1%} Res:{drone['rescued_count']}"
            text = self.font_small.render(drone_text, True, Color.BLACK)
            self.screen.blit(text, (panel_x + 15, y_offset))
            y_offset += line_height
    
    def render(self):
        """Render complete GUI frame"""
        self.screen.fill(Color.WHITE)
        
        self.draw_simulation_area()
        self.draw_info_panel()
        
        pygame.display.flip()
    
    def handle_events(self) -> bool:
        """Handle user input. Returns False if quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
        return True
    
    def add_episode_reward(self, reward: float):
        """Add episode reward to history"""
        self.episode_rewards.append(reward)
    
    def add_episode_rescues(self, rescues: int):
        """Add episode rescues to history"""
        self.episode_rescues.append(rescues)
    
    def close(self):
        """Cleanup"""
        pygame.quit()


def run_simulation_with_gui(env, agent, num_episodes=10, render=True):
    """Run simulation with real-time GUI visualization"""
    
    if render:
        gui = SimulationGUI(env, agent)
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        
        for step in range(800):
            # Agent selects actions
            obs_list = [obs[i, :] for i in range(len(obs))]
            positions = np.array([d['pos'] for d in env.get_drone_data()])
            rescue_flags = np.array([d['in_rescue'] for d in env.get_drone_data()])
            
            actions, _, _ = agent.select_action(
                obs_list=obs_list,
                positions=positions,
                rescue_flags=rescue_flags
            )
            
            # Convert actions to dict
            action_dict = {}
            for i, drone in enumerate(env.drones.values()):
                action_dict[drone.id] = actions[i] if isinstance(actions, np.ndarray) else actions
            
            # Step environment
            obs, reward, done, info = env.step(action_dict)
            episode_reward += reward
            
            # Render
            if render:
                if not gui.handle_events():
                    gui.close()
                    return
                
                gui.add_episode_reward(episode_reward)
                gui.render()
                gui.clock.tick(60)  # 60 FPS
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        print(f"[EP {episode+1:3d}] Reward: {episode_reward:7.2f} | Rescues: {env.total_rescues}")
    
    if render:
        gui.close()
    
    return episode_rewards

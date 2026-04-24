"""
Web Server for 2D Swarm Simulation
Serves real-time simulation data to HTML frontend
"""

import sys
import os
from flask import Flask, render_template, jsonify
from flask_cors import CORS
import numpy as np
import torch
import json
from threading import Thread
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unified_gnn_ppo_agent import UnifiedGNNPPOAgent
from simulation.sim_2d_environment import Sim2DEnvironment


app = Flask(__name__, 
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'static'))
CORS(app)

# Global state
simulation_state = {
    'running': False,
    'episode': 0,
    'step': 0,
    'episode_reward': 0.0,
    'total_rescues': 0,
    'drones': [],
    'rescue_sites': [],
    'graph_edges': [],
    'metrics': {
        'avg_battery': 0.0,
        'rescues_this_episode': 0,
        'reward_history': [],
        'graph_connectivity': 0
    }
}

# Global environment and agent
env = None
agent = None
checkpoint_path = None


def initialize_simulation(episodes=50, checkpoint=None):
    """Initialize environment and agent"""
    global env, agent, checkpoint_path
    
    checkpoint_path = checkpoint
    
    # Create 2D environment
    env = Sim2DEnvironment(
        num_drones=5,
        grid_size=1000,
        comm_range=300
    )
    
    # Create agent
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = UnifiedGNNPPOAgent(
        num_drones=5,
        obs_dim=9,
        act_dim=3,
        gnn_hidden=64,
        gnn_heads=4,
        communication_range=300.0,
        device=device
    )
    
    # Load checkpoint if provided
    if checkpoint:
        ckpt = torch.load(checkpoint, weights_only=False)
        agent.gnn_comm.load_state_dict(ckpt['gnn_state'])
        agent.actor.load_state_dict(ckpt['actor_state'])
        agent.critic.load_state_dict(ckpt['critic_state'])
    
    return episodes


def run_simulation_loop(num_episodes=50):
    """Main simulation loop"""
    global simulation_state, env, agent
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0.0
        
        for step in range(800):
            # Get agent actions
            obs_list = [obs[i, :] for i in range(len(obs))]
            positions = np.array([d['pos'] for d in env.get_drone_data()])
            rescue_flags = np.array([d['in_rescue'] for d in env.get_drone_data()])
            
            actions, _, _ = agent.select_action(
                obs_list=obs_list,
                positions=positions,
                rescue_flags=rescue_flags
            )
            
            # Convert to dict
            action_dict = {
                f"Drone{i+1}": actions[i] if isinstance(actions, np.ndarray) else actions
                for i in range(5)
            }
            
            # Step environment
            obs, reward, done, info = env.step(action_dict)
            episode_reward += reward
            
            # Update global state
            graph_data = env.get_graph_data()
            drone_data = env.get_drone_data()
            
            simulation_state.update({
                'episode': episode + 1,
                'step': step + 1,
                'episode_reward': episode_reward,
                'total_rescues': env.total_rescues,
                'drones': drone_data,
                'rescue_sites': [site.tolist() for site in graph_data['rescue_sites']],
                'graph_edges': graph_data['edges'],
                'metrics': {
                    'avg_battery': float(np.mean([d['battery'] for d in drone_data])),
                    'rescues_this_episode': len([d for d in drone_data if d['rescued_count'] > 0]),
                    'reward_history': simulation_state['metrics']['reward_history'] + [episode_reward],
                    'graph_connectivity': len(graph_data['edges'])
                }
            })
            
            time.sleep(0.01)  # 100 FPS update rate
            
            if done:
                break


@app.route('/')
def index():
    """Serve main page"""
    return render_template('simulation.html')


@app.route('/api/state')
def get_state():
    """Get current simulation state"""
    return jsonify(simulation_state)


@app.route('/api/start', methods=['POST'])
def start_simulation():
    """Start new simulation"""
    global simulation_state
    
    simulation_state['running'] = True
    
    # Run in background thread
    thread = Thread(target=lambda: run_simulation_loop(num_episodes=50), daemon=True)
    thread.start()
    
    return jsonify({'status': 'started'})


@app.route('/api/stop', methods=['POST'])
def stop_simulation():
    """Stop simulation"""
    global simulation_state
    simulation_state['running'] = False
    return jsonify({'status': 'stopped'})


if __name__ == '__main__':
    print("[INIT] Initializing 2D Swarm Simulation Web Server")
    
    # Initialize with mock checkpoint
    initialize_simulation(episodes=50, checkpoint=None)
    
    print("[READY] Starting web server at http://localhost:5000")
    print("Open browser and navigate to http://localhost:5000")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)

"""
2D Swarm Simulation Module
Includes environment, GUI, and training scripts
"""

from .sim_2d_environment import Sim2DEnvironment
from .sim_2d_gui import SimulationGUI, run_simulation_with_gui

__all__ = ['Sim2DEnvironment', 'SimulationGUI', 'run_simulation_with_gui']

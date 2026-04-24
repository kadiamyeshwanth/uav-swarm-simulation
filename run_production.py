#!/usr/bin/env python3
"""
Production Simulation Entry Point

Orchestrates hardware backend, models, configs, and logging for
professional deployment (simulation or real hardware).

Usage:
    python run_production.py --backend airsim --log-level INFO
    python run_production.py --backend pixhawk --config custom_config.yaml
"""

import argparse
import sys
import logging
import time
import numpy as np
from pathlib import Path

# Configure logging before any module imports
from logging_config import setup_logging, configure_all_loggers

logger = setup_logging(__name__)

# Pre-patch ultralytics before it's imported anywhere
# This handles Windows permission errors during git repo detection
try:
    import sys
    import pathlib
    _original_exists = pathlib.Path.exists
    
    def _patched_exists(self):
        """Patched Path.exists that handles WpSystem permission errors."""
        try:
            return _original_exists(self)
        except OSError as e:
            if "security ID structure is invalid" in str(e).lower() or ("WpSystem" in str(self) and ".git" in str(self)):
                return False  # Treat inaccessible system paths as non-existent
            raise
    
    pathlib.Path.exists = _patched_exists
except Exception as e:
    logger.debug(f"Could not pre-patch pathlib: {e}")

# Now import project modules
from config.config_manager import ConfigManager
from hardware.hardware_interface import HardwareBackend
from hardware.airsim_backend import AirSimBackend
from hardware.pixhawk_backend import PixhawkBackend
from models.yolo_real import YOLOv3Real, ModelManager
from envs.disaster_env import DisasterEnv


class ProductionSimulation:
    """
    Production-grade simulation orchestrator.
    
    Integrates:
      - Hardware backend abstraction
      - Configuration management
      - Real algorithm weights (YOLOv3)
      - Professional logging
      - Model versioning
    """

    def __init__(self, args):
        self.args = args
        self.logger = logging.getLogger(__name__)

        # Setup: Configs
        self.config_manager = ConfigManager("config")
        if args.config:
            self.config_manager.load_config_file(args.config)
        self.logger.info(f"Config: {self.config_manager.to_json(pretty=False)[:200]}...")

        # Setup: Model Manager
        self.model_manager = ModelManager("checkpoints")
        self.logger.info(f"Models available: {list(self.model_manager.list_models().keys())}")

        # Setup: Real YOLOv3
        model_cfg = self.config_manager.get_model_config()
        self.yolo = YOLOv3Real(
            model_name=model_cfg.yolo_model,
            device=model_cfg.yolo_device,
            confidence_threshold=model_cfg.yolo_confidence,
        )
        if self.yolo.is_loaded:
            self.logger.info(f"[OK] YOLOv3 loaded: {self.yolo.get_inference_stats()}")
        else:
            self.logger.warning("YOLOv3 not available; will use simulated detection")

        # Setup: Environment (backend is initialized by the environment)
        self.env = None
        self.backend = None  # Will be created by DisasterEnv if needed

    def _create_backend(self) -> HardwareBackend:
        """Create and initialize hardware backend."""
        hw_cfg = self.config_manager.get_hardware_config()
        config_dict = {
            "ip": hw_cfg.ip,
            "port": hw_cfg.port,
            "timeout_s": hw_cfg.timeout_s,
        }

        if hw_cfg.backend == "airsim":
            backend = AirSimBackend(hw_cfg.drone_ids, config_dict)
        elif hw_cfg.backend == "pixhawk":
            backend = PixhawkBackend(hw_cfg.drone_ids, config_dict)
        else:
            self.logger.error(f"Unknown backend: {hw_cfg.backend}")
            return None

        if not backend.connect():
            self.logger.error(f"Failed to connect to {hw_cfg.backend}")
            return None

        self.logger.info(f"[OK] Backend ready: {hw_cfg.backend}")
        return backend

    def run_training_loop(self, num_episodes: int = 10):
        """Run training loop using DisasterEnv with real models."""
        self.logger.info(f"Starting training loop: {num_episodes} episodes")

        try:
            # Create the environment
            self.env = DisasterEnv()
            
            for episode in range(num_episodes):
                self.logger.info(f"\n{'='*60}")
                self.logger.info(f"Episode {episode + 1}/{num_episodes}")
                self.logger.info(f"{'='*60}")

                # Set curriculum
                self.env.set_curriculum(episode)
                
                # Reset environment
                obs = self.env.reset()
                if obs is None:
                    self.logger.warning("Reset failed; skipping episode")
                    continue

                # Run episode
                step = 0
                total_rewards = {d: 0.0 for d in self.env.drone_ids}
                
                while step < self.env.max_steps:
                    # Dummy random actions for each drone (in real training, this would come from the GNN-PPO policy)
                    actions = {}
                    for drone_id in self.env.drone_ids:
                        # Random action in [-1, 1]^3
                        actions[drone_id] = np.array([
                            np.random.uniform(-1, 1),  # vx
                            np.random.uniform(-1, 1),  # vy
                            np.random.uniform(-1, 1),  # yaw_rate
                        ])

                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions)
                    
                    # Accumulate rewards
                    for drone_id, reward in rewards.items():
                        if drone_id != "__all__":
                            total_rewards[drone_id] += reward
                    
                    step += 1

                    if step % 50 == 0:
                        avg_reward = np.mean([total_rewards[d] for d in self.env.drone_ids])
                        self.logger.debug(f"Step {step}/{self.env.max_steps}, Avg Reward: {avg_reward:.2f}")

                    # Check if episode is done
                    if dones.get("__all__", False):
                        self.logger.info(f"Episode ended at step {step}")
                        break

                # End of episode summary
                avg_reward = np.mean([total_rewards[d] for d in self.env.drone_ids])
                self.logger.info(
                    f"Episode {episode + 1} done: {step} steps, "
                    f"Avg Reward: {avg_reward:.2f}"
                )

        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as e:
            self.logger.error(f"Training failed: {e}", exc_info=True)
        finally:
            self.cleanup()

    def run_inference_only(self, num_steps: int = 100):
        """Run inference-only mode (no training)."""
        self.logger.info(f"Starting inference mode: {num_steps} steps")

        try:
            for step in range(num_steps):
                for drone_id in self.backend.drone_ids:
                    # Capture and process
                    image = self.backend.capture_image(drone_id)
                    if image is not None and self.yolo.is_loaded:
                        detected, confidence, boxes = self.yolo.detect(image)
                        if detected and step % 10 == 0:
                            self.logger.debug(
                                f"[{drone_id}] Person: {confidence:.3f} "
                                f"(step {step})"
                            )

                if step % 20 == 0:
                    stats = self.yolo.get_inference_stats()
                    self.logger.info(
                        f"Inference step {step}: "
                        f"{stats.get('fps', 0):.1f} FPS, "
                        f"latency {stats.get('mean_ms', 0):.1f} ms"
                    )

                time.sleep(0.01)  # Simulate step duration

        except KeyboardInterrupt:
            self.logger.info("Inference interrupted by user")
        finally:
            self.cleanup()

    def benchmark_models(self):
        """Benchmark models and log performance."""
        self.logger.info("Running model benchmark...")

        # YOLOv3 already collecting inference stats
        stats = self.yolo.get_inference_stats()
        self.logger.info(f"YOLOv3 Performance: {stats}")

        # Export model card
        self.model_manager.export_model_card(
            "yolov3",
            "8.0.0",
            "model_card_benchmark.md",
        )

    def save_configs(self):
        """Persist all configs to disk."""
        self.config_manager.save_config("config")
        self.logger.info("Configs saved")

    def cleanup(self):
        """Graceful shutdown."""
        self.logger.info("Cleaning up...")
        if self.backend:
            self.backend.disconnect()
        self.logger.info("Shutdown complete")


def main():
    parser = argparse.ArgumentParser(
        description="Production UAV Swarm Simulation with Real Models"
    )
    parser.add_argument(
        "--backend",
        choices=["airsim", "pixhawk"],
        default="airsim",
        help="Hardware backend",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Custom config YAML file",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "inference", "benchmark"],
        default="train",
        help="Execution mode",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of training episodes",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of inference steps",
    )

    args = parser.parse_args()

    # Configure logging globally
    configure_all_loggers("logs", level=args.log_level)

    logger.info("="*70)
    logger.info("UAV SWARM SIMULATION - PRODUCTION MODE")
    logger.info("="*70)
    logger.info(f"Backend: {args.backend}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Log Level: {args.log_level}")
    logger.info("="*70)

    # Create and run simulation
    sim = ProductionSimulation(args)

    if args.mode == "train":
        sim.run_training_loop(num_episodes=args.episodes)
    elif args.mode == "inference":
        sim.run_inference_only(num_steps=args.steps)
    elif args.mode == "benchmark":
        sim.benchmark_models()

    sim.save_configs()


if __name__ == "__main__":
    main()

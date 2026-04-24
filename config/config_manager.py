"""
Production Configuration Management

Handles YAML-based configs for easy deployment and switching between:
  - Simulation (AirSim) vs. Real Hardware (Pixhawk)
  - Different model versions
  - Environment parameters
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import json

logger = logging.getLogger(__name__)


@dataclass
class EnvironmentConfig:
    """Environment runtime parameters."""
    max_steps: int = 500
    grid_size: int = 50
    cell_size: float = 2.0
    wind_speed_ms: float = 0.0
    ambient_noise_db: float = 50.0


@dataclass
class HardwareConfig:
    """Hardware backend configuration."""
    backend: str = "airsim"  # "airsim", "pixhawk", "tello"
    ip: str = "127.0.0.1"
    port: int = 41451
    timeout_s: float = 5.0
    drone_ids: list = None
    
    def __post_init__(self):
        if self.drone_ids is None:
            self.drone_ids = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5"]


@dataclass
class ModelConfig:
    """AI model configuration."""
    yolo_model: str = "yolov3"  # "yolov3", "yolov8n", "yolov8s"
    yolo_device: str = "auto"  # "cpu", "cuda:0", "mps"
    yolo_confidence: float = 0.85
    gnn_hidden_dim: int = 128
    gnn_num_layers: int = 2


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    acoustic_radius_m: float = 40.0
    n_channels: int = 4
    sample_rate_hz: int = 16000
    vad_snr_threshold_db: float = 3.0
    ghdss_suppression_db: float = 12.0


@dataclass
class TrainingConfig:
    """PPO training parameters."""
    learning_rate: float = 5e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    clip_param: float = 0.2
    num_workers: int = 8
    num_gpus: float = 1.0


class ConfigManager:
    """
    Production configuration management with YAML persistence.
    """

    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Load configs
        self.env_config = EnvironmentConfig()
        self.hardware_config = HardwareConfig()
        self.model_config = ModelConfig()
        self.audio_config = AudioConfig()
        self.training_config = TrainingConfig()

        # Try to load from defaults
        self._load_defaults()

        logger.info(f"Config manager initialized at {self.config_dir}")

    def _load_defaults(self) -> None:
        """Load default configs from YAML files."""
        files = {
            "environment.yaml": self.env_config,
            "hardware.yaml": self.hardware_config,
            "models.yaml": self.model_config,
            "audio.yaml": self.audio_config,
            "training.yaml": self.training_config,
        }

        for filename, config_obj in files.items():
            path = self.config_dir / filename
            if path.exists():
                try:
                    data = self._load_yaml(path)
                    self._update_dataclass(config_obj, data)
                    logger.debug(f"Loaded {filename}")
                except Exception as e:
                    logger.warning(f"Failed to load {filename}: {e}")

    def load_config_file(self, file_path: str) -> Dict[str, Any]:
        """
        Load arbitrary YAML config file.
        
        Args:
            file_path: Path to YAML file
            
        Returns:
            Parsed config dict
        """
        try:
            data = self._load_yaml(Path(file_path))
            logger.info(f"Loaded config from {file_path}")
            return data
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}

    def save_config(self, output_dir: str = None) -> bool:
        """
        Save current config to YAML files.
        
        Args:
            output_dir: Directory to save configs (default: self.config_dir)
            
        Returns:
            True if successful
        """
        output_dir = Path(output_dir or self.config_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files = {
            "environment.yaml": self.env_config,
            "hardware.yaml": self.hardware_config,
            "models.yaml": self.model_config,
            "audio.yaml": self.audio_config,
            "training.yaml": self.training_config,
        }

        try:
            for filename, config_obj in files.items():
                path = output_dir / filename
                data = asdict(config_obj)
                self._save_yaml(path, data)
            logger.info(f"Configs saved to {output_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to save configs: {e}")
            return False

    def get_env_config(self) -> EnvironmentConfig:
        """Get environment config."""
        return self.env_config

    def get_hardware_config(self) -> HardwareConfig:
        """Get hardware config."""
        return self.hardware_config

    def get_model_config(self) -> ModelConfig:
        """Get model config."""
        return self.model_config

    def get_audio_config(self) -> AudioConfig:
        """Get audio config."""
        return self.audio_config

    def get_training_config(self) -> TrainingConfig:
        """Get training config."""
        return self.training_config

    def update_hardware_config(self, backend: Optional[str] = None, **kwargs) -> None:
        """
        Update hardware config programmatically.
        
        Example:
            cfg.update_hardware_config(backend="pixhawk", ip="192.168.1.100")
        """
        if backend:
            self.hardware_config.backend = backend
        for key, value in kwargs.items():
            if hasattr(self.hardware_config, key):
                setattr(self.hardware_config, key, value)
        logger.info(f"Updated hardware config")

    def update_model_config(self, **kwargs) -> None:
        """Update model config."""
        for key, value in kwargs.items():
            if hasattr(self.model_config, key):
                setattr(self.model_config, key, value)
        logger.info(f"Updated model config")

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        """Export all configs as nested dict."""
        return {
            "environment": asdict(self.env_config),
            "hardware": asdict(self.hardware_config),
            "models": asdict(self.model_config),
            "audio": asdict(self.audio_config),
            "training": asdict(self.training_config),
        }

    def to_json(self, pretty: bool = True) -> str:
        """Export all configs as JSON."""
        indent = 2 if pretty else None
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def _load_yaml(file_path: Path) -> Dict[str, Any]:
        """Load YAML file."""
        with open(file_path, "r") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _save_yaml(file_path: Path, data: Dict[str, Any]) -> None:
        """Save YAML file."""
        with open(file_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _update_dataclass(obj, data: Dict[str, Any]) -> None:
        """Update dataclass instance from dict."""
        for key, value in data.items():
            if hasattr(obj, key):
                setattr(obj, key, value)

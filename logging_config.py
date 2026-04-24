"""
Production-Grade Logging Configuration

Features:
  - Console + File logging with rotation
  - Structured logging (JSON export)
  - Performance metrics collection
  - Debug/Info/Warning/Error levels
"""

import logging
import logging.handlers
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Format log records as JSON for machine parsing."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


def setup_logging(
    name: str,
    log_dir: str = "logs",
    level: str = "INFO",
    enable_json: bool = False,
) -> logging.Logger:
    """
    Setup production logging for a module.
    
    Args:
        name: Logger name (typically __name__)
        log_dir: Directory for log files
        level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR")
        enable_json: Enable JSON output format
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    # Skip if already configured
    if logger.handlers:
        return logger

    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # File handler with rotation (10MB, keep 5 backups)
    file_handler = logging.handlers.RotatingFileHandler(
        log_path / f"{name}.log",
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
    )
    file_handler.setLevel(getattr(logging, level))

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level))

    # Formatters
    if enable_json:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s — %(levelname)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class PerformanceLogger:
    """
    Track and log performance metrics (latency, throughput, etc.).
    """

    def __init__(self, name: str, log_dir: str = "logs"):
        self.logger = logging.getLogger(f"{name}.perf")
        self.metrics_file = Path(log_dir) / f"{name}_metrics.jsonl"
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)

    def log_metric(self, metric_name: str, value: float, tags: Optional[Dict[str, Any]] = None) -> None:
        """
        Log a performance metric.
        
        Args:
            metric_name: Name of metric (e.g., "inference_time_ms")
            value: Metric value
            tags: Optional dict of tags (e.g., {"model": "yolov3", "device": "gpu"})
        """
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "metric": metric_name,
            "value": value,
            "tags": tags or {},
        }
        try:
            with open(self.metrics_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to log metric: {e}")

    def log_batch(self, metrics: Dict[str, float], tags: Optional[Dict[str, Any]] = None) -> None:
        """Log multiple metrics at once."""
        for metric_name, value in metrics.items():
            self.log_metric(metric_name, value, tags)


# Global logging setup
def configure_all_loggers(log_dir: str = "logs", level: str = "INFO") -> None:
    """Configure logging for all project modules."""
    modules = [
        "uav_swarm_simulation",
        "hardware",
        "models",
        "training",
        "envs",
        "audio",
        "vision",
    ]

    for module in modules:
        setup_logging(module, log_dir=log_dir, level=level)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level))

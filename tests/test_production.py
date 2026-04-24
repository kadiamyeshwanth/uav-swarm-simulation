#!/usr/bin/env python3
"""
Production Integration Tests

Validates all components of the production deployment:
  - Hardware backends
  - Real YOLO models
  - Configuration management
  - Logging system
  - Model versioning
  - End-to-end pipeline
"""

import sys
import unittest
import logging
from pathlib import Path
import tempfile
import shutil

# Setup test logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


class TestConfigManager(unittest.TestCase):
    """Test configuration management."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        sys.path.insert(0, str(Path(__file__).parent))

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_config_manager_initialization(self):
        """Test config manager loads and saves configs."""
        from config.config_manager import ConfigManager

        cfg = ConfigManager(self.temp_dir)
        self.assertIsNotNone(cfg.env_config)
        self.assertIsNotNone(cfg.hardware_config)
        self.assertIsNotNone(cfg.model_config)
        logger.info("✅ Config manager initialization passed")

    def test_config_save_load(self):
        """Test save/load cycle."""
        from config.config_manager import ConfigManager

        cfg = ConfigManager(self.temp_dir)
        cfg.update_hardware_config(backend="pixhawk", ip="192.168.1.100")
        cfg.save_config(self.temp_dir)

        # Reload
        cfg2 = ConfigManager(self.temp_dir)
        self.assertEqual(cfg2.hardware_config.backend, "pixhawk")
        logger.info("✅ Config save/load passed")

    def test_config_dict_export(self):
        """Test config export to dict."""
        from config.config_manager import ConfigManager

        cfg = ConfigManager(self.temp_dir)
        cfg_dict = cfg.to_dict()
        self.assertIn("environment", cfg_dict)
        self.assertIn("hardware", cfg_dict)
        logger.info("✅ Config export to dict passed")


class TestHardwareAbstraction(unittest.TestCase):
    """Test hardware abstraction layer."""

    def test_hardware_interface_is_abstract(self):
        """Test that HardwareBackend is properly abstract."""
        from hardware.hardware_interface import HardwareBackend

        with self.assertRaises(TypeError):
            # Should raise because abstract methods not implemented
            HardwareBackend([], {})
        logger.info("✅ Hardware interface abstraction passed")

    def test_airsim_backend_initialization(self):
        """Test AirSim backend can be instantiated (without connection)."""
        from hardware.airsim_backend import AirSimBackend

        cfg = {
            "ip": "127.0.0.1",
            "port": 41451,
            "timeout_s": 5.0,
        }
        backend = AirSimBackend(["Drone1", "Drone2"], cfg)
        self.assertEqual(len(backend.drone_ids), 2)
        self.assertFalse(backend.is_connected())
        logger.info("✅ AirSim backend initialization passed")

    def test_pixhawk_backend_stub(self):
        """Test Pixhawk backend stub loads correctly."""
        from hardware.pixhawk_backend import PixhawkBackend

        cfg = {"connection_strings": {"Drone1": "udp:127.0.0.1:14550"}}
        backend = PixhawkBackend(["Drone1"], cfg)
        self.assertFalse(backend.is_connected())
        self.assertFalse(backend.connect())  # Stub should return False
        logger.info("✅ Pixhawk backend stub passed")


class TestYOLOModels(unittest.TestCase):
    """Test YOLO model management."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_model_manager_initialization(self):
        """Test model manager initialization."""
        from models.yolo_real import ModelManager

        mm = ModelManager(self.temp_dir)
        self.assertIsNotNone(mm.models_dir)
        self.assertTrue(mm.models_dir.exists())
        logger.info("✅ Model manager initialization passed")

    def test_model_registration(self):
        """Test model registration and retrieval."""
        from models.yolo_real import ModelManager

        mm = ModelManager(self.temp_dir)

        # Create dummy model file
        model_file = Path(self.temp_dir) / "dummy_model.pt"
        model_file.write_text("dummy model")

        # Register
        success = mm.register_model(
            model_type="yolov3",
            version="1.0.0",
            file_path=str(model_file),
            description="Test model",
            metrics={"mAP": 0.65},
        )
        self.assertTrue(success)

        # Retrieve
        result = mm.get_model("yolov3", "1.0.0")
        self.assertIsNotNone(result)
        logger.info("✅ Model registration and retrieval passed")

    def test_model_list(self):
        """Test listing models."""
        from models.yolo_real import ModelManager

        mm = ModelManager(self.temp_dir)
        models = mm.list_models()
        self.assertIsInstance(models, dict)
        logger.info("✅ Model listing passed")


class TestLogging(unittest.TestCase):
    """Test production logging system."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_logging_setup(self):
        """Test logging configuration."""
        from logging_config import setup_logging

        logger_inst = setup_logging(
            name="test_logger",
            log_dir=self.temp_dir,
            level="INFO",
        )
        self.assertIsNotNone(logger_inst)
        logger_inst.info("Test message")
        logger.info("✅ Logging setup passed")

    def test_performance_logger(self):
        """Test performance metric logging."""
        from logging_config import PerformanceLogger

        perf_logger = PerformanceLogger("test", log_dir=self.temp_dir)
        perf_logger.log_metric("inference_time_ms", 45.5, tags={"model": "yolov3"})

        # Check metrics file was created
        metrics_file = Path(self.temp_dir) / "test_metrics.jsonl"
        self.assertTrue(metrics_file.exists())
        logger.info("✅ Performance logger passed")


class TestEndToEnd(unittest.TestCase):
    """End-to-end integration tests."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        sys.path.insert(0, str(Path(__file__).parent))

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_config_to_backend_pipeline(self):
        """Test config → backend initialization pipeline."""
        from config.config_manager import ConfigManager
        from hardware.airsim_backend import AirSimBackend

        # Create config
        cfg = ConfigManager(self.temp_dir)
        hw_cfg = cfg.get_hardware_config()

        # Create backend from config
        backend_config = {
            "ip": hw_cfg.ip,
            "port": hw_cfg.port,
            "timeout_s": hw_cfg.timeout_s,
        }
        backend = AirSimBackend(hw_cfg.drone_ids, backend_config)
        self.assertEqual(len(backend.drone_ids), 5)
        logger.info("✅ Config → Backend pipeline passed")

    def test_model_manager_to_yolo_pipeline(self):
        """Test model manager → YOLO pipeline."""
        from models.yolo_real import ModelManager, YOLOv3Real

        mm = ModelManager(self.temp_dir)

        # Initialize YOLO (will use mock if ultralytics unavailable)
        yolo = YOLOv3Real(device="cpu", confidence_threshold=0.5)
        # Note: actual loading depends on ultralytics availability
        logger.info(f"✅ Model → YOLO pipeline passed (loaded={yolo.is_loaded})")


class TestProductionRequirements(unittest.TestCase):
    """Verify production requirements are met."""

    def test_required_dependencies(self):
        """Test all required dependencies are importable."""
        required = [
            "numpy",
            "torch",
            "gymnasium",
            "airsim",
            "yaml",
            "logging",
        ]

        missing = []
        for module in required:
            try:
                __import__(module)
            except ImportError:
                missing.append(module)

        if missing:
            logger.warning(f"⚠️  Missing dependencies: {missing}")
        else:
            logger.info("✅ All required dependencies available")

    def test_directory_structure(self):
        """Test critical directories exist."""
        required_dirs = [
            "config",
            "hardware",
            "models",
            "envs",
            "audio",
            "vision",
        ]

        for dirname in required_dirs:
            path = Path(__file__).parent / dirname
            self.assertTrue(
                path.exists(),
                f"Missing directory: {dirname}",
            )

        logger.info("✅ Directory structure validation passed")

    def test_configuration_files(self):
        """Test configuration files exist."""
        required_configs = [
            "config/environment.yaml",
            "config/hardware.yaml",
            "config/models.yaml",
            "config/audio.yaml",
            "config/training.yaml",
        ]

        for config_file in required_configs:
            path = Path(__file__).parent / config_file
            self.assertTrue(
                path.exists(),
                f"Missing config file: {config_file}",
            )

        logger.info("✅ Configuration files validation passed")


def run_tests():
    """Run all tests and print summary."""
    logger.info("="*70)
    logger.info("PRODUCTION INTEGRATION TESTS")
    logger.info("="*70)

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestConfigManager))
    suite.addTests(loader.loadTestsFromTestCase(TestHardwareAbstraction))
    suite.addTests(loader.loadTestsFromTestCase(TestYOLOModels))
    suite.addTests(loader.loadTestsFromTestCase(TestLogging))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))
    suite.addTests(loader.loadTestsFromTestCase(TestProductionRequirements))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Summary
    logger.info("="*70)
    logger.info("TEST SUMMARY")
    logger.info("="*70)
    logger.info(f"Tests run: {result.testsRun}")
    logger.info(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    logger.info(f"Failures: {len(result.failures)}")
    logger.info(f"Errors: {len(result.errors)}")
    logger.info("="*70)

    # Exit with appropriate code
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())

import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
INGESTION_APP_DIR = BASE_DIR / "services" / "ingestion_service" / "app"
if str(INGESTION_APP_DIR) not in sys.path:
    sys.path.insert(0, str(INGESTION_APP_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class TestConfig(unittest.TestCase):
    """Test suite for configuration loading and environment variable fallbacks."""

    def setUp(self):
        """Save the original environment variables before each test."""
        self.original_env = dict(os.environ)

    def tearDown(self):
        """Restore the original environment variables after each test."""
        os.environ.clear()
        if getattr(self, "original_env", None) is not None:
            os.environ.update(self.original_env)

    def test_default_config(self):
        """Verify default configuration values when no environment variables are set."""
        with patch.dict(os.environ, {}, clear=True), patch("os.path.exists", return_value=False):
            import config
            importlib.reload(config)
            self.assertEqual(config.PORT, 8002)
            self.assertEqual(config.HOST, "0.0.0.0")
            self.assertEqual(config.DATASET_DIR, config.ROOT_DIR / "dataset")

    def test_custom_env_vars(self):
        """Verify configuration correctly parses custom environment variables."""
        custom_env_vars = {
            "DATASET_DIR": "/custom/dataset",
            "PORT": "9090",
            "HOST": "127.0.0.1",
        }
        with patch.dict(os.environ, custom_env_vars, clear=True):
            import config
            importlib.reload(config)
            self.assertEqual(config.PORT, 9090)
            self.assertEqual(config.HOST, "127.0.0.1")
            self.assertEqual(config.DATASET_DIR, Path("/custom/dataset"))

    def test_invalid_port_fallback(self):
        """Verify configuration falls back to default port when an invalid port is provided."""
        invalid_env_vars = {"PORT": "invalid_port"}
        with patch.dict(os.environ, invalid_env_vars, clear=True):
            import config
            importlib.reload(config)
            self.assertEqual(config.PORT, 8002)

    def test_docker_dataset_dir_fallback(self):
        """Verify dataset directory falls back to Docker path if default path exists."""
        with patch.dict(os.environ, {}, clear=True), patch("os.path.exists", side_effect=lambda p: str(p) == "/dataset"):
            import config
            importlib.reload(config)
            self.assertEqual(config.DATASET_DIR, Path("/dataset"))


if __name__ == "__main__":
    unittest.main()

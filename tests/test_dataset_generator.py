import unittest
from unittest.mock import mock_open, patch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

from dataset_generator import generate_dataset, payments_yaml

class TestDatasetGenerator(unittest.TestCase):
    """Unit tests for dataset generator script functionality."""

    @patch('dataset_generator.os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    @patch('builtins.print')
    def test_generate_dataset(self, mock_print, mock_file_open, mock_makedirs):
        """Test dataset generation creates expected directories and writes yaml content.

        Args:
            mock_print (MagicMock): Mock for built-in print function.
            mock_file_open (MagicMock): Mock for built-in open function.
            mock_makedirs (MagicMock): Mock for os.makedirs function.

        Raises:
            ValueError: If payments_yaml is None.
        """
        if payments_yaml is None:
            raise ValueError("payments_yaml is required and cannot be None")
        generate_dataset()
        mock_makedirs.assert_called_once_with("dataset", exist_ok=True)
        mock_file_open.assert_called_once_with("dataset/payments_v2.yaml", "w")
        mock_file_open().write.assert_called_once_with(payments_yaml.strip())
        mock_print.assert_called_once_with("Dataset generated successfully in ./dataset/")

if __name__ == '__main__':
    unittest.main()

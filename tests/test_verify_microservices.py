import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestVerifyMicroservices(unittest.TestCase):
    @patch("httpx.Client")
    def test_verify_microservices_execution(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client

        health_resp = MagicMock()
        health_resp.status_code = 200
        health_resp.json.return_value = {"status": "ok"}

        parse_resp = MagicMock()
        parse_resp.json.return_value = {
            "total_chunks": 10,
            "processed_files": ["file1.txt"],
        }

        db_resp = MagicMock()
        db_resp.json.return_value = {"count": 5, "fixed_chunks": []}

        search_resp = MagicMock()
        search_resp.json.return_value = {
            "bm25": [1],
            "dense": [1],
            "cross_encoder": [1],
        }

        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {"models": ["gemma3:4b"]}

        def get_side_effect(url="", **kwargs):
            if url == "/health":
                return health_resp
            if url == "/api/database":
                return db_resp
            if url == "/api/models":
                return models_resp
            return health_resp

        def post_side_effect(url="", **kwargs):
            if url == "/api/parse-dataset":
                return parse_resp
            if url == "/api/search":
                return search_resp
            return MagicMock(status_code=200, json=lambda: {})

        mock_client.get.side_effect = get_side_effect
        mock_client.post.side_effect = post_side_effect

        stream_ctx = MagicMock()
        mock_stream = MagicMock()
        mock_stream.iter_lines.return_value = [
            'data: {"token": "hello"}',
            'data: {"done": true}',
        ]
        stream_ctx.__enter__.return_value = mock_stream
        mock_client.stream.return_value = stream_ctx

        import importlib

        if "scripts.verify_microservices" in sys.modules:
            importlib.reload(sys.modules["scripts.verify_microservices"])
        else:
            importlib.import_module("scripts.verify_microservices")

        base_urls = [
            (call.kwargs or {}).get("base_url")
            or (call.args[0] if getattr(call, "args", None) else None)
            for call in mock_client_cls.call_args_list
        ]
        self.assertIn("http://localhost:8002", base_urls)
        self.assertIn("http://localhost:8001", base_urls)
        self.assertIn("http://localhost:8000", base_urls)

    @patch("httpx.Client")
    def test_verify_microservices_handles_exceptions(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_client.get.side_effect = Exception("Connection refused")
        mock_client.post.side_effect = Exception("Connection refused")
        mock_client.stream.side_effect = Exception("Connection refused")

        import importlib

        try:
            if "scripts.verify_microservices" in sys.modules:
                importlib.reload(sys.modules["scripts.verify_microservices"])
            else:
                importlib.import_module("scripts.verify_microservices")
        except Exception as e:
            self.fail(f"Script should handle service connection errors gracefully, raised {e}")


if __name__ == "__main__":
    unittest.main()

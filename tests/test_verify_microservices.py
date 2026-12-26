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

    @patch("httpx.Client")
    def test_verify_microservices_fixed_chunks_fallback(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client

        health_resp = MagicMock(status_code=200, json=lambda: {"status": "ok"})
        parse_resp = MagicMock(json=lambda: {})
        db_resp = MagicMock(json=lambda: {"fixed_chunks": ["chunk1", "chunk2", "chunk3"]})
        search_resp = MagicMock(json=lambda: {})
        models_resp = MagicMock(status_code=200, json=lambda: {"models": []})

        def get_side_effect(url="", **kwargs):
            if url == "/api/database":
                return db_resp
            if url == "/api/models":
                return models_resp
            return health_resp

        mock_client.get.side_effect = get_side_effect
        mock_client.post.side_effect = lambda url="", **kwargs: parse_resp if url == "/api/parse-dataset" else search_resp

        stream_ctx = MagicMock()
        mock_stream = MagicMock()
        mock_stream.iter_lines.return_value = ['data: {"done": true}']
        stream_ctx.__enter__.return_value = mock_stream
        mock_client.stream.return_value = stream_ctx

        import importlib
        if "scripts.verify_microservices" in sys.modules:
            importlib.reload(sys.modules["scripts.verify_microservices"])
        else:
            importlib.import_module("scripts.verify_microservices")

    @patch("httpx.Client")
    def test_verify_microservices_sse_varied_lines(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client

        health_resp = MagicMock(status_code=200, json=lambda: {"status": "ok"})
        mock_client.get.return_value = health_resp
        mock_client.post.return_value = MagicMock(status_code=200, json=lambda: {})

        stream_ctx = MagicMock()
        mock_stream = MagicMock()
        mock_stream.iter_lines.return_value = [
            "",
            ": keep-alive comment",
            "event: ping",
            'data: {"other": "value"}',
            'data: {"token": "hello"}',
            'data: {"done": true}',
            'data: {"token": "ignored after done"}',
        ]
        stream_ctx.__enter__.return_value = mock_stream
        mock_client.stream.return_value = stream_ctx

        import importlib
        if "scripts.verify_microservices" in sys.modules:
            importlib.reload(sys.modules["scripts.verify_microservices"])
        else:
            importlib.import_module("scripts.verify_microservices")

    @patch("httpx.Client")
    def test_verify_microservices_partial_service_failure(self, mock_client_cls):
        client_ingestion = MagicMock()
        client_rag = MagicMock()
        client_orchestrator = MagicMock()

        client_ingestion.get.return_value = MagicMock(status_code=200, json=lambda: {"status": "ok"})
        client_ingestion.post.return_value = MagicMock(json=lambda: {"total_chunks": 1, "processed_files": []})

        client_rag.get.side_effect = Exception("RAG service timeout")

        client_orchestrator.get.return_value = MagicMock(status_code=200, json=lambda: {"status": "ok"})
        client_orchestrator.post.return_value = MagicMock(status_code=200, json=lambda: {})
        stream_ctx = MagicMock()
        mock_stream = MagicMock()
        mock_stream.iter_lines.return_value = ['data: {"done": true}']
        stream_ctx.__enter__.return_value = mock_stream
        client_orchestrator.stream.return_value = stream_ctx

        instances = [client_ingestion, client_rag, client_orchestrator]

        def client_factory(*args, **kwargs):
            mock_inst = MagicMock()
            if instances:
                curr = instances.pop(0)
                mock_inst.__enter__.return_value = curr
            return mock_inst

        mock_client_cls.side_effect = client_factory

        import importlib
        try:
            if "scripts.verify_microservices" in sys.modules:
                importlib.reload(sys.modules["scripts.verify_microservices"])
            else:
                importlib.import_module("scripts.verify_microservices")
        except Exception as e:
            self.fail(f"Script should handle individual microservice failure gracefully, raised {e}")


if __name__ == "__main__":
    unittest.main()

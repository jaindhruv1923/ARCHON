import json
import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
INGESTION_APP_DIR = os.path.join(REPO_ROOT, 'services', 'ingestion_service', 'app')

if INGESTION_APP_DIR not in sys.path:
    sys.path.insert(0, INGESTION_APP_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from chunker import (
        chunk_file_content,
        chunk_markdown_doc,
        chunk_openapi_spec,
        chunk_postman_collection,
        compute_chunk_hash,
    )
except ImportError:
    from services.ingestion_service.app.chunker import (
        chunk_file_content,
        chunk_markdown_doc,
        chunk_openapi_spec,
        chunk_postman_collection,
        compute_chunk_hash,
    )


class TestComputeChunkHash(unittest.TestCase):
    """Tests for the compute_chunk_hash utility function."""

    def test_hash_length_and_determinism(self):
        text = "sample text content"
        hash_one = compute_chunk_hash(text)
        hash_two = compute_chunk_hash(text)
        self.assertEqual(len(hash_one), 16)
        self.assertEqual(hash_one, hash_two)

    def test_different_inputs_produce_different_hashes(self):
        hash_one = compute_chunk_hash("text A")
        hash_two = compute_chunk_hash("text B")
        self.assertNotEqual(hash_one, hash_two)


class TestChunkOpenAPISpec(unittest.TestCase):
    """Tests for parsing and chunking OpenAPI specification data."""

    def test_valid_openapi_spec(self):
        spec = {
            "info": {"title": "User API", "version": "2.0"},
            "paths": {
                "/users": {
                    "get": {
                        "summary": "Get users",
                        "description": "Returns a list of users",
                        "tags": ["Users"],
                        "parameters": [{"name": "limit", "in": "query"}],
                        "responses": {"200": {"description": "OK"}},
                    },
                    "post": {
                        "summary": "Create user",
                        "requestBody": {"content": "json"},
                        "responses": {"201": {"description": "Created"}},
                    },
                }
            },
        }
        chunks = chunk_openapi_spec(spec, "openapi.json")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["api_title"], "User API")
        self.assertEqual(chunks[0]["endpoint"], "GET /users")
        self.assertEqual(chunks[0]["source"], "openapi.json")
        self.assertIn("GET /users", chunks[0]["text"])
        self.assertIn("Category: Users", chunks[0]["text"])

    def test_invalid_and_ignored_methods(self):
        spec = {
            "info": {},
            "paths": {
                "/invalid": "not_a_dict",
                "/test": {
                    "invalid_method": {"summary": "Ignored"},
                    "get": "not_a_dict_details",
                },
            },
        }
        chunks = chunk_openapi_spec(spec, "spec.json")
        self.assertEqual(len(chunks), 0)


class TestChunkPostmanCollection(unittest.TestCase):
    """Tests for parsing and chunking Postman collections."""

    def test_valid_postman_collection(self):
        collection = {
            "info": {"name": "Test Collection"},
            "item": [
                {
                    "name": "Auth",
                    "item": [
                        {
                            "name": "Login",
                            "request": {
                                "method": "POST",
                                "url": {"raw": "https://api.test/login"},
                                "description": "Login user",
                                "header": [{"key": "Content-Type", "value": "application/json"}],
                                "body": {"mode": "raw"},
                            },
                        }
                    ],
                },
                {
                    "name": "Ping",
                    "request": {
                        "method": "GET",
                        "url": "https://api.test/ping",
                    },
                },
            ],
        }
        chunks = chunk_postman_collection(collection, "postman.json")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["endpoint"], "POST https://api.test/login")
        self.assertIn("Folder: Auth", chunks[0]["text"])
        self.assertEqual(chunks[1]["endpoint"], "GET https://api.test/ping")
        self.assertIn("Folder: Root", chunks[1]["text"])


class TestChunkMarkdownDoc(unittest.TestCase):
    """Tests for parsing and chunking markdown documentation."""

    def test_markdown_chunking(self):
        content = "# Overview\nIntro text\n## Section 1\nDetails 1\n## Section 2\nDetails 2"
        chunks = chunk_markdown_doc(content, "docs.md")
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["endpoint"], "# Overview")
        self.assertEqual(chunks[1]["endpoint"], "## Section 1")
        self.assertIn("[docs.md] Section:", chunks[0]["text"])


class TestChunkFileContent(unittest.TestCase):
    """Tests for dispatcher function chunk_file_content across different file types."""

    def test_yaml_openapi(self):
        yaml_data = b"info:\n  title: YAML API\npaths:\n  /health:\n    get:\n      summary: Health check\n"
        chunks = chunk_file_content(yaml_data, "api.yaml")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["api_title"], "YAML API")

    def test_json_postman(self):
        data = json.dumps({"info": {"name": "Coll"}, "item": []}).encode("utf-8")
        chunks = chunk_file_content(data, "collection.json")
        self.assertTrue(isinstance(chunks, list))

    def test_txt_fallback(self):
        content = b"Plain log output line 1"
        chunks = chunk_file_content(content, "app.log")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["endpoint"], "General")
        self.assertEqual(chunks[0]["text"], "Plain log output line 1")

    def test_corrupted_yaml_json_fallback(self):
        corrupt = b"{ invalid json content"
        chunks = chunk_file_content(corrupt, "spec.json")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["endpoint"], "General")

    def test_empty_file_content(self):
        chunks = chunk_file_content(b"", "empty.txt")
        self.assertEqual(len(chunks), 0)


if __name__ == "__main__":
    unittest.main()

import os

"""
Configuration module for the orchestrator service.

Loads environment variables for network binding, downstream microservice URLs,
and default model selection.
"""

try:
    PORT: int = int(os.getenv("PORT", "8000"))
except ValueError:
    PORT: int = 8000

HOST: str = os.getenv("HOST", "0.0.0.0")

RAG_SERVICE_URL: str = os.getenv("RAG_SERVICE_URL", "http://localhost:8001")
INGESTION_SERVICE_URL: str = os.getenv("INGESTION_SERVICE_URL", "http://localhost:8002")
OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434")

DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gemma3:4b")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import threading

from .config import PORT
from .search_engine import SearchEngine

app = FastAPI(
    title="RAG & Hybrid Search Microservice",
    version="1.0.0",
    description="Dual-engine Lexical + Dense Vector retrieval with MS-Marco Cross-Encoder neural re-ranking"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = SearchEngine()

# Start background model loading and data synchronization
threading.Thread(target=engine.initialize_models_and_data, daemon=True).start()

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class IngestRequest(BaseModel):
    chunks: List[Dict[str, Any]]

@app.get("/health")
def health():
    """Checks the health and readiness status of the RAG microservice.

    Returns:
        dict: A dictionary containing service status, name, readiness flag, and indexed chunk count.
    """
    return {
        "status": "healthy",
        "service": "rag_service",
        "ready": engine.ready,
        "indexed_chunks": engine.collection.count() if engine.collection else 0
    }

@app.post("/api/search")
def search(req: SearchRequest):
    """Executes hybrid retrieval and neural re-ranking across BM25 and ChromaDB.

    Args:
        req (SearchRequest): The search request body containing the query string and top_k parameter.

    Returns:
        dict: Search results matching the query.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty")
    if req.top_k <= 0:
        raise HTTPException(status_code=400, detail="top_k must be a positive integer")
    return engine.search(req.query, top_k=req.top_k)

@app.post("/api/ingest")
def ingest(req: IngestRequest):
    """Ingests newly parsed chunks from Ingestion Service into ChromaDB and BM25 index.

    Args:
        req (IngestRequest): The ingestion request containing a list of chunks to ingest.

    Returns:
        dict: Status message with ingested count and total count.
    """
    count = engine.ingest_chunks(req.chunks)
    return {
        "status": "success",
        "ingested_count": count,
        "total_count": engine.collection.count() if engine.collection else 0
    }

@app.post("/api/sync")
def sync_dataset():
    """Triggers dataset synchronization with Ingestion Service.

    Returns:
        dict: Status message with total count after synchronization.
    """
    engine.sync_with_ingestion_service()
    return {
        "status": "success",
        "total_count": engine.collection.count() if engine.collection else 0
    }

@app.get("/api/database")
def get_database():
    """Returns indexed documents and metadata for diagnostic inspection.

    Returns:
        dict: A dictionary containing fixed chunks, semantic chunks, and total count, or an error description if uninitialized.
    """
    try:
        if not engine.collection:
            return {"error": "Database not initialized", "fixed_chunks": [], "semantic_chunks": []}
        all_docs = engine.collection.get()
        docs = all_docs.get('documents', [])
        metas = all_docs.get('metadatas', [])
        
        semantic_chunks = [
            f"[{m['source']}]\n{d}" if m and m.get("source") else d
            for d, m in zip(docs, metas)
        ]
                
        return {
            "fixed_chunks": engine.docs_texts or [],
            "semantic_chunks": semantic_chunks,
            "count": len(docs)
        }
    except Exception as e:
        return {"error": str(e), "fixed_chunks": [], "semantic_chunks": []}

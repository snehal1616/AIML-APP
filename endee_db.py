"""
endee_db.py
-----------
Vector database layer — backed by ChromaDB (local, no server needed).
ChromaDB persists data to disk in the ./chroma_data folder so your
knowledge base survives app restarts.

The public API (ensure_index, upsert_documents, semantic_search,
get_index_stats) is intentionally identical to the Endee version so
the rest of the codebase needs zero changes.
"""

import os
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

INDEX_NAME   = os.getenv("ENDEE_INDEX_NAME", "rag_knowledge_base")
PERSIST_DIR  = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
TOP_K        = int(os.getenv("TOP_K", "5"))


# ── Client initialisation ─────────────────────────────────────────────────────

def get_client() -> chromadb.PersistentClient:
    """
    Return a ChromaDB persistent client.
    Data is saved to PERSIST_DIR so it survives restarts.
    """
    client = chromadb.PersistentClient(
        path=PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    return client


# ── Index management ──────────────────────────────────────────────────────────

def ensure_index(client: chromadb.PersistentClient) -> None:
    """
    Create the ChromaDB collection if it does not already exist.
    get_or_create_collection is idempotent — safe to call every startup.
    """
    client.get_or_create_collection(
        name=INDEX_NAME,
        metadata={"hnsw:space": "cosine"},   # cosine distance for text embeddings
    )
    print(f"[VectorDB] Collection '{INDEX_NAME}' ready at '{PERSIST_DIR}'.")


# ── Write operations ──────────────────────────────────────────────────────────

def upsert_documents(
    client: chromadb.PersistentClient,
    texts: list[str],
    embeddings: list[list[float]],
    source_label: Optional[str] = None,
) -> list[str]:
    """
    Store a batch of text chunks and their embeddings.

    ChromaDB upsert fields:
      - ids        : unique string IDs
      - embeddings : pre-computed float vectors
      - documents  : the raw text (returned in query results)
      - metadatas  : arbitrary key-value metadata
    """
    if len(texts) != len(embeddings):
        raise ValueError("texts and embeddings must have the same length.")

    collection = client.get_or_create_collection(
        name=INDEX_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids       = [str(uuid.uuid4()) for _ in texts]
    metadatas = [{"source": source_label or "user_upload"} for _ in texts]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"[VectorDB] Upserted {len(texts)} document(s) into '{INDEX_NAME}'.")
    return ids


# ── Read operations ───────────────────────────────────────────────────────────

def semantic_search(
    client: chromadb.PersistentClient,
    query_embedding: list[float],
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Find the top-k most similar chunks to the query embedding.

    Returns a list of dicts with keys:
      - id         : document ID
      - similarity : cosine similarity (1 - distance)
      - text       : original chunk text
      - source     : source label
    """
    collection = client.get_or_create_collection(
        name=INDEX_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Guard: can't query more results than documents stored
    count = collection.count()
    if count == 0:
        return []
    top_k = min(top_k, count)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Flatten ChromaDB's nested list response
    output = []
    for doc, meta, dist, doc_id in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
        results["ids"][0],
    ):
        # ChromaDB returns cosine *distance* (0=identical, 2=opposite)
        # Convert to similarity score in [0, 1]
        similarity = round(1 - dist / 2, 4)
        output.append(
            {
                "id": doc_id,
                "similarity": similarity,
                "text": doc,
                "source": meta.get("source", ""),
            }
        )

    return output


# ── Utility ───────────────────────────────────────────────────────────────────

def get_index_stats(client: chromadb.PersistentClient) -> dict:
    """Return basic stats about the collection."""
    collection = client.get_or_create_collection(
        name=INDEX_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return {
        "collection": INDEX_NAME,
        "vector_count": collection.count(),
        "persist_directory": PERSIST_DIR,
    }

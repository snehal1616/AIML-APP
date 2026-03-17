"""
rag_pipeline.py
---------------
Implements the full Retrieval-Augmented Generation (RAG) pipeline:

  1. Ingest  — split raw text into chunks, embed them, store in Endee
  2. Retrieve — embed the user query, search Endee for similar chunks
  3. Generate — build a prompt from retrieved context, call the LLM

All OpenAI calls are isolated here so swapping to another provider only
requires changes in this file.
"""

import os
import textwrap
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

import endee_db

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL",  "text-embedding-3-small")
CHAT_MODEL       = os.getenv("CHAT_MODEL",       "gpt-4o-mini")
TOP_K            = int(os.getenv("TOP_K", "5"))

# Maximum characters per text chunk when splitting long documents
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100   # characters of overlap between consecutive chunks

# ── OpenAI client ─────────────────────────────────────────────────────────────

def _get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Add it to your .env file."
        )
    return OpenAI(api_key=OPENAI_API_KEY)


# ── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split a long string into overlapping chunks so that each chunk fits
    comfortably within the embedding model's token limit.

    Overlap ensures that sentences near chunk boundaries are represented
    in at least two chunks, reducing information loss.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap   # slide forward with overlap

    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of text strings into embedding vectors using OpenAI.
    Returns a list of float arrays, one per input text.
    """
    client = _get_openai_client()

    # OpenAI's embedding endpoint accepts up to 2048 inputs per request
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    # Sort by index to guarantee order matches the input list
    embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    return embeddings


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_text(
    raw_text: str,
    source_label: Optional[str] = None,
) -> int:
    """
    Full ingestion pipeline for a single document:
      1. Split the text into chunks
      2. Embed each chunk with OpenAI
      3. Store chunks + embeddings in Endee

    Returns the number of chunks stored.
    """
    chunks = chunk_text(raw_text)
    if not chunks:
        raise ValueError("The provided text is empty after stripping whitespace.")

    print(f"[RAG] Ingesting '{source_label}' → {len(chunks)} chunk(s)...")

    embeddings = embed_texts(chunks)

    db_client = endee_db.get_client()
    endee_db.ensure_index(db_client)
    endee_db.upsert_documents(db_client, chunks, embeddings, source_label)

    return len(chunks)


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_context(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the user query and search Endee for the most relevant chunks.
    Returns a ranked list of result dicts (see endee_db.semantic_search).
    """
    query_embedding = embed_texts([query])[0]

    db_client = endee_db.get_client()
    results = endee_db.semantic_search(db_client, query_embedding, top_k=top_k)

    return results


# ── Generation ────────────────────────────────────────────────────────────────

def build_prompt(query: str, context_chunks: list[dict]) -> str:
    """
    Assemble the RAG prompt that is sent to the LLM.

    The prompt instructs the model to answer ONLY from the provided context
    so that it does not hallucinate information not in the knowledge base.
    """
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']} | Relevance: {c['similarity']}]\n{c['text']}"
        for c in context_chunks
    )

    prompt = textwrap.dedent(f"""
        You are a helpful assistant. Answer the user's question using ONLY the
        context provided below. If the answer is not contained in the context,
        say "I don't have enough information to answer that question."

        === CONTEXT ===
        {context_text}

        === QUESTION ===
        {query}

        === ANSWER ===
    """).strip()

    return prompt


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """
    Generate a natural-language answer using the retrieved context (RAG).

    Steps:
      1. Build a prompt that includes the retrieved chunks as context
      2. Send the prompt to the OpenAI chat model
      3. Return the model's response text
    """
    if not context_chunks:
        return "No relevant documents were found in the knowledge base for your query."

    prompt = build_prompt(query, context_chunks)
    client = _get_openai_client()

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable assistant that answers questions "
                    "strictly based on the provided context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,   # low temperature → more factual, less creative
        max_tokens=1024,
    )

    return response.choices[0].message.content.strip()


# ── Full RAG query (convenience wrapper) ──────────────────────────────────────

def rag_query(query: str, top_k: int = TOP_K) -> dict:
    """
    End-to-end RAG query:
      1. Retrieve relevant chunks from Endee
      2. Generate an answer with the LLM

    Returns a dict with:
      - answer   : the generated answer string
      - sources  : list of retrieved context chunks (for display / citation)
    """
    context_chunks = retrieve_context(query, top_k=top_k)
    answer = generate_answer(query, context_chunks)

    return {
        "answer": answer,
        "sources": context_chunks,
    }

# 🤖 AI RAG Chatbot using Endee

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from your own documents. It uses [Endee](https://github.com/endee-io/endee) as the vector database for semantic search, OpenAI for embeddings and response generation, and Streamlit for the UI.

---

## Features

- **Document ingestion** — paste text or upload `.txt` files directly from the UI
- **Semantic chunking** — long documents are split into overlapping chunks for better retrieval
- **Vector storage** — embeddings are stored in Endee with metadata for fast ANN search
- **Semantic search** — queries are embedded and matched against stored vectors using cosine similarity
- **RAG pipeline** — retrieved context is injected into the LLM prompt so answers are grounded in your data
- **Source citations** — every answer shows which chunks were retrieved and their similarity scores
- **Index stats** — live view of the Endee index from the sidebar

---

## Tech Stack

| Layer | Technology |
|---|---|
| Vector Database | [Endee](https://endee.io) (Docker) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI `gpt-4o-mini` |
| UI | [Streamlit](https://streamlit.io) |
| Language | Python 3.11+ |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Streamlit UI                         │
│  ┌──────────────────┐          ┌──────────────────────────┐ │
│  │  Sidebar         │          │  Chat Interface          │ │
│  │  (Ingestion)     │          │  (Q&A)                   │ │
│  └────────┬─────────┘          └────────────┬─────────────┘ │
└───────────┼────────────────────────────────┼───────────────┘
            │                                │
            ▼                                ▼
┌───────────────────────────────────────────────────────────┐
│                     rag_pipeline.py                       │
│                                                           │
│  ingest_text()          rag_query()                       │
│  ┌──────────────┐       ┌──────────────────────────────┐  │
│  │ chunk_text() │       │ retrieve_context()           │  │
│  │ embed_texts()│       │   └─ embed_texts(query)      │  │
│  └──────┬───────┘       │   └─ semantic_search(Endee)  │  │
│         │               │ generate_answer()            │  │
│         │               │   └─ build_prompt()          │  │
│         │               │   └─ OpenAI Chat API         │  │
│         │               └──────────────────────────────┘  │
└─────────┼──────────────────────────┬────────────────────────┘
          │                          │
          ▼                          ▼
┌──────────────────────┐   ┌──────────────────────────────┐
│    OpenAI API        │   │        endee_db.py           │
│  Embeddings +        │   │  upsert_documents()          │
│  Chat Completions    │   │  semantic_search()           │
└──────────────────────┘   └──────────────┬───────────────┘
                                          │
                                          ▼
                           ┌──────────────────────────────┐
                           │   Endee Vector Database      │
                           │   (Docker · port 8080)       │
                           │   Index: rag_knowledge_base  │
                           └──────────────────────────────┘
```

### Data Flow

**Ingestion:**
```
Raw Text → chunk_text() → embed_texts() → endee_db.upsert_documents() → Endee Index
```

**Query:**
```
User Question → embed_texts() → endee_db.semantic_search() → Top-K Chunks
             → build_prompt(chunks) → OpenAI Chat → Answer
```

---

## Project Structure

```
project/
├── app.py              # Streamlit UI — ingestion sidebar + chat interface
├── endee_db.py         # Endee integration — index management, upsert, search
├── rag_pipeline.py     # RAG pipeline — chunking, embedding, retrieval, generation
├── docker-compose.yml  # Endee server (one command to start)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md
```

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- Docker + Docker Compose v2
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Step 1 — Clone the repo

```bash
git clone https://github.com/your-username/ai-rag-chatbot-endee.git
cd ai-rag-chatbot-endee
```

### Step 2 — Start Endee

```bash
docker compose up -d
```

Endee will be available at `http://localhost:8080`. You can open the dashboard in your browser to verify.

### Step 3 — Set up Python environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 4 — Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your `OPENAI_API_KEY`. All other values have sensible defaults.

### Step 5 — Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## How Endee is Used

| Operation | Endee API call | Where |
|---|---|---|
| Create index on first run | `client.create_index(...)` | `endee_db.ensure_index()` |
| Store document embeddings | `index.upsert([...])` | `endee_db.upsert_documents()` |
| Semantic search | `index.query(vector=..., top_k=...)` | `endee_db.semantic_search()` |
| Index health check | `index.describe()` | `endee_db.get_index_stats()` |

Endee stores each document chunk as a vector with its original text in the `meta` field. When a user asks a question, the query is embedded and Endee returns the most similar chunks using HNSW-based approximate nearest-neighbour search with cosine distance.

---

## Example Usage

1. Start the app and open `http://localhost:8501`
2. In the sidebar, paste this text and click **Add to Knowledge Base**:

   > "Endee is a high-performance open-source vector database built for AI search and retrieval workloads. It supports dense and sparse vector search, payload filtering, and Docker-based deployment."

3. In the chat, ask: **"What is Endee used for?"**
4. The chatbot retrieves the relevant chunk from Endee and answers based on it.

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `ENDEE_BASE_URL` | `http://localhost:8080/api/v1` | Endee server URL |
| `ENDEE_AUTH_TOKEN` | *(empty)* | Auth token if set in docker-compose |
| `ENDEE_INDEX_NAME` | `rag_knowledge_base` | Name of the Endee index |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `EMBEDDING_DIMENSION` | `1536` | Vector dimension (must match model) |
| `CHAT_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `TOP_K` | `5` | Number of chunks retrieved per query |

---

## Screenshots

> *Add screenshots of the running app here after your first run.*
>
> Suggested screenshots:
> - Sidebar with a document being ingested
> - Chat interface showing a question and answer with source citations
> - Endee dashboard at `http://localhost:8080`

---

## Stopping the Server

```bash
docker compose down          # stop (data persists)
docker compose down -v       # stop and delete all data
```

---

## License

MIT
#   A I M L - A P P  
 
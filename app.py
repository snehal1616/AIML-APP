"""
app.py
------
Streamlit UI for the AI RAG Chatbot powered by Endee vector database.

Layout:
  - Sidebar  : document ingestion (paste text or upload a .txt file)
  - Main area: chat interface for asking questions
"""

import streamlit as st
import rag_pipeline
import endee_db

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI RAG Chatbot · Endee",
    page_icon="🤖",
    layout="wide",
)

# ── Session state initialisation ──────────────────────────────────────────────

if "messages" not in st.session_state:
    # Each message: {"role": "user"|"assistant", "content": str}
    st.session_state.messages = []

if "ingestion_log" not in st.session_state:
    st.session_state.ingestion_log = []


# ── Helper: check Endee connectivity ─────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def init_endee():
    """
    Connect to Endee and ensure the index exists.
    Cached so it only runs once per Streamlit session.
    Returns (client, error_message).
    """
    try:
        client = endee_db.get_client()
        endee_db.ensure_index(client)
        return client, None
    except Exception as e:
        return None, str(e)


# ── Sidebar — Document Ingestion ──────────────────────────────────────────────

with st.sidebar:
    st.title("📚 Knowledge Base")
    st.caption("Add documents to the Endee vector store.")

    st.divider()

    # --- Paste raw text ---
    st.subheader("Paste Text")
    source_name = st.text_input(
        "Source label (optional)",
        placeholder="e.g. company_policy, product_manual",
    )
    raw_text = st.text_area(
        "Document text",
        height=200,
        placeholder="Paste any text you want the chatbot to know about…",
    )

    if st.button("➕ Add to Knowledge Base", use_container_width=True):
        if not raw_text.strip():
            st.warning("Please paste some text before adding.")
        else:
            with st.spinner("Embedding and storing…"):
                try:
                    n_chunks = rag_pipeline.ingest_text(
                        raw_text,
                        source_label=source_name or "pasted_text",
                    )
                    msg = f"✅ Added {n_chunks} chunk(s) from '{source_name or 'pasted_text'}'"
                    st.session_state.ingestion_log.append(msg)
                    st.success(msg)
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    st.divider()

    # --- Upload .txt file ---
    st.subheader("Upload a .txt File")
    uploaded_file = st.file_uploader("Choose a plain-text file", type=["txt"])

    if uploaded_file is not None:
        file_label = uploaded_file.name.replace(".txt", "")
        if st.button("📤 Upload & Ingest", use_container_width=True):
            with st.spinner(f"Processing '{uploaded_file.name}'…"):
                try:
                    file_text = uploaded_file.read().decode("utf-8", errors="ignore")
                    n_chunks = rag_pipeline.ingest_text(file_text, source_label=file_label)
                    msg = f"✅ Ingested '{uploaded_file.name}' → {n_chunks} chunk(s)"
                    st.session_state.ingestion_log.append(msg)
                    st.success(msg)
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.divider()

    # --- Index stats ---
    st.subheader("Index Stats")
    if st.button("🔄 Refresh Stats", use_container_width=True):
        try:
            client, err = init_endee()
            if err:
                st.error(f"Cannot connect to ChromaDB: {err}")
            else:
                stats = endee_db.get_index_stats(client)
                st.json(stats)
        except Exception as e:
            st.error(str(e))

    # --- Ingestion history ---
    if st.session_state.ingestion_log:
        st.divider()
        st.subheader("Ingestion History")
        for entry in reversed(st.session_state.ingestion_log[-10:]):
            st.caption(entry)


# ── Main area — Chat Interface ────────────────────────────────────────────────

st.title("🤖 AI RAG Chatbot")
st.caption(
    "Ask anything about the documents you've added to the knowledge base. "
    "Answers are grounded in your data via Endee semantic search."
)

# Connection status banner
client, conn_error = init_endee()
if conn_error:
    st.error(
        f"⚠️ Cannot initialise ChromaDB: {conn_error}\n\n"
        "Try reinstalling dependencies:\n"
        "```\npip install -r requirements.txt\n```"
    )
    st.stop()
else:
    st.success("✅ Connected to ChromaDB (local vector store)", icon="🗄️")

st.divider()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if user_query := st.chat_input("Ask a question about your documents…"):

    # Display user message immediately
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate RAG response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer…"):
            try:
                result = rag_pipeline.rag_query(user_query)
                answer  = result["answer"]
                sources = result["sources"]

                # Display the answer
                st.markdown(answer)

                # Show retrieved sources in an expander for transparency
                if sources:
                    with st.expander(f"📎 {len(sources)} source(s) retrieved from Endee"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(
                                f"**[{i}] Source:** `{src['source']}` &nbsp;|&nbsp; "
                                f"**Similarity:** `{src['similarity']}`"
                            )
                            st.text(src["text"][:400] + ("…" if len(src["text"]) > 400 else ""))
                            st.divider()

            except EnvironmentError as e:
                answer = f"⚠️ Configuration error: {e}"
                st.error(answer)
            except Exception as e:
                answer = f"❌ An error occurred: {e}"
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

# Clear chat button
if st.session_state.messages:
    if st.button("🗑️ Clear Chat", use_container_width=False):
        st.session_state.messages = []
        st.rerun()

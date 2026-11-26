"""
DocuMind AI - Local Document Intelligence & RAG powered by Ollama
A private, offline-first AI assistant for chatting with your documents.
"""

import os
import importlib
import streamlit as st
from document_loader import load_file
import rag_engine
from ollama_client import OllamaClient, DEFAULT_OLLAMA_HOST

# ---------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Local Ollama RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: -webkit-linear-gradient(45deg, #FF4B4B, #FF8A00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .subtitle {
        color: #888;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .status-badge-ok {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .status-badge-err {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .doc-stat-box {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 10px;
        border-left: 4px solid #FF4B4B;
    }
    .source-card {
        background-color: #f9f9fb;
        border-left: 3px solid #007bff;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 4px;
        font-size: 0.9rem;
    }
    .scope-badge {
        background-color: #e8f4fd;
        color: #0c5460;
        border: 1px solid #bee5eb;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        display: inline-block;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)


def render_sources(sources):
    """Render an expandable list of retrieved source chunks."""
    if not sources:
        return
    with st.expander(f"📚 View Retrieved Sources ({len(sources)} chunks)", expanded=False):
        for src in sources:
            page_info = f"| Page/Section: {src['page']}" if src.get("page") else ""
            st.markdown(f"""
            <div class="source-card">
                <strong>Source:</strong> {src['source']} {page_info}
                | <em>Match Score: {src['score']:.2f}</em><br>
                {src['text']}
            </div>
            """, unsafe_allow_html=True)


QUICK_ACTIONS = {
    "summarize": {
        "button": "📝 Summarize",
        "label": "Summarize",
        "instruction": (
            "Provide a clear, well-structured summary of the document(s) below. "
            "Cover the main purpose, core sections/topics, and key conclusions, "
            "citing source filenames and pages/sections."
        ),
    },
    "takeaways": {
        "button": "🎯 Key Takeaways",
        "label": "Extract Key Takeaways from",
        "instruction": (
            "Extract the most important key takeaways, factual highlights, and actionable insights "
            "from the document(s) below as concise bullet points, citing source filenames and pages/sections."
        ),
    },
    "qa": {
        "button": "❓ Study Q&A",
        "label": "Generate Study Q&A for",
        "instruction": (
            "Generate 5 insightful question-and-answer pairs based strictly on the document(s) below "
            "to test comprehension. Include source filename and page/section citations for each answer."
        ),
    },
}


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
_rag_mtime = os.path.getmtime(rag_engine.__file__)
if st.session_state.get("_rag_engine_mtime") != _rag_mtime:
    if "_rag_engine_mtime" in st.session_state or not hasattr(rag_engine.VectorStore, "get_sources"):
        importlib.reload(rag_engine)
    st.session_state["_rag_engine_mtime"] = _rag_mtime

VectorStore = rag_engine.VectorStore

if (
    "vector_store" not in st.session_state
    or not isinstance(st.session_state.vector_store, VectorStore)
    or not hasattr(st.session_state.vector_store, "get_sources")
    or not hasattr(st.session_state.vector_store, "build_document_context")
):
    old_store = st.session_state.get("vector_store")
    new_store = VectorStore()
    if old_store is not None and getattr(old_store, "chunks", None):
        new_store.chunks = list(old_store.chunks)
        new_store.bm25.fit([c["text"] for c in new_store.chunks])
        new_store.dense_embeddings = getattr(old_store, "dense_embeddings", None)
        new_store.embedding_model = getattr(old_store, "embedding_model", None)
    st.session_state.vector_store = new_store

if "uploaded_files_summary" not in st.session_state:
    st.session_state.uploaded_files_summary = []

if "scoped_sources" not in st.session_state:
    st.session_state.scoped_sources = []

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 Hello! I am **DocuMind AI**, your private local assistant powered by Ollama.\n\n"
                       "You can upload your PDFs, Word documents, Markdown, or text files in the sidebar, "
                       "or try asking questions right away!",
            "sources": []
        }
    ]

if "ollama_host" not in st.session_state:
    st.session_state.ollama_host = DEFAULT_OLLAMA_HOST


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Ollama Configuration")

    st.text_input(
        "Ollama Server URL",
        key="ollama_host",
        help="Local default: http://localhost:11434. On Render/cloud, set OLLAMA_HOST or enter your remote/tunneled Ollama URL."
    )
    active_host = (st.session_state.ollama_host or DEFAULT_OLLAMA_HOST).strip()

    client = OllamaClient(host=active_host)
    health = client.check_connection()
    is_connected = health["connected"]
    installed_models = client.list_models() if is_connected else []

    # Connection Status indicator
    if is_connected:
        st.markdown(
            f'<div class="status-badge-ok">🟢 Connected to Ollama (v{health["version"]})</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="status-badge-err">🔴 Ollama Disconnected</div>',
            unsafe_allow_html=True
        )
        st.error(health["message"])
        st.info(
            "💡 **To connect Ollama:**\n"
            "- **Local:** Run `ollama serve` in PowerShell/Terminal and refresh.\n"
            "- **Deployed (Render):** Set `OLLAMA_HOST` or enter your remote/tunneled Ollama URL above."
        )

    # Model selector
    if installed_models:
        default_idx = 0
        model_name = st.selectbox("Select LLM Model", installed_models, index=default_idx)
    else:
        model_name = st.text_input(
            "Model Name",
            value="llama3",
            help="Type an installed model name (e.g. llama3, mistral, phi3, gemma2, qwen2.5)"
        )
        if is_connected:
            st.caption("⚠️ No models detected. Run `ollama pull llama3` in PowerShell to download one.")

    # Advanced Model Settings
    with st.expander("🛠️ Generation Parameters", expanded=False):
        temperature = st.slider("Temperature", 0.0, 1.0, 0.4, 0.05, help="Lower = more factual/deterministic, Higher = more creative")
        top_p = st.slider("Top-P", 0.1, 1.0, 0.9, 0.05)
        top_k_chunks = st.slider("Max Retrieved Chunks (Top-K)", 1, 8, 4)
        chunk_size = st.slider("Chunk Size (characters)", 300, 1500, 700, 50)
        chunk_overlap = st.slider("Chunk Overlap", 50, 300, 150, 25)
        system_instruction = st.text_area(
            "Custom System Prompt",
            value="You are an expert AI assistant. Answer the user question accurately based on the provided document context. If the context does not contain the answer, acknowledge that and use your general knowledge while clearly distinguishing between facts from documents and general knowledge. Always cite sources when referencing documents."
        )

    st.markdown("---")
    st.markdown("### 📂 Document Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "txt", "md", "csv", "json"],
        accept_multiple_files=True,
        help="Upload PDF, Word, text, or markdown files to query with AI."
    )

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        load_samples = st.button("🧪 Load Samples", use_container_width=True, help="Load built-in AI Handbook & Quantum Guide")
    with col_btn2:
        clear_docs = st.button("🗑️ Clear Docs", use_container_width=True, help="Reset the vector knowledge base")

    if clear_docs:
        st.session_state.vector_store.clear()
        st.session_state.uploaded_files_summary = []
        st.session_state.scoped_sources = []
        st.success("Knowledge base cleared!")
        st.rerun()

    # Load Sample Documents
    if load_samples:
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_documents")
        loaded_count = 0
        existing_names = {item["name"] for item in st.session_state.uploaded_files_summary}
        if os.path.exists(sample_dir):
            for fname in os.listdir(sample_dir):
                fpath = os.path.join(sample_dir, fname)
                if os.path.isfile(fpath) and fname not in existing_names:
                    with open(fpath, "rb") as f:
                        file_bytes = f.read()
                    docs = load_file(fname, file_bytes)
                    chunks_added = st.session_state.vector_store.add_documents(
                        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                    )
                    st.session_state.uploaded_files_summary.append({
                        "name": fname,
                        "chunks": chunks_added,
                        "pages": len(docs)
                    })
                    loaded_count += 1
            if loaded_count > 0:
                st.success(f"Loaded {loaded_count} sample documents!")
                st.rerun()
            else:
                st.info("Sample documents are already loaded.")

    # Process uploaded files
    if uploaded_files:
        new_files_to_process = [
            f for f in uploaded_files 
            if not any(item["name"] == f.name for item in st.session_state.uploaded_files_summary)
        ]
        if new_files_to_process:
            with st.spinner("Indexing uploaded documents..."):
                for up_file in new_files_to_process:
                    file_bytes = up_file.read()
                    docs = load_file(up_file.name, file_bytes)
                    chunks_added = st.session_state.vector_store.add_documents(
                        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                    )
                    st.session_state.uploaded_files_summary.append({
                        "name": up_file.name,
                        "chunks": chunks_added,
                        "pages": len(docs)
                    })
            st.success(f"Indexed {len(new_files_to_process)} document(s)!")
            st.rerun()

    # Display Knowledge Base Status
    total_chunks = len(st.session_state.vector_store.chunks)
    total_docs = len(st.session_state.uploaded_files_summary)
    indexed_sources = st.session_state.vector_store.get_sources()

    st.markdown(f"""
    <div class="doc-stat-box">
        <strong>📚 Indexed Documents:</strong> {total_docs}<br>
        <strong>🧩 Total Text Chunks:</strong> {total_chunks}
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.uploaded_files_summary:
        with st.expander("📄 Indexed Files List", expanded=False):
            for doc_item in st.session_state.uploaded_files_summary:
                st.write(f"- **{doc_item['name']}** ({doc_item['chunks']} chunks, {doc_item['pages']} sections)")

    # Scope Chat to Specific Files
    if indexed_sources:
        st.session_state.scoped_sources = [
            s for s in st.session_state.scoped_sources if s in indexed_sources
        ]
        st.multiselect(
            "🎯 Scope Chat to Specific Files",
            options=indexed_sources,
            key="scoped_sources",
            help="Leave empty to search all indexed documents, or pick specific files to restrict retrieval."
        )

    st.markdown("---")
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()


# ---------------------------------------------------------
# Main Application Content
# ---------------------------------------------------------
st.markdown('<div class="main-title">🧠 DocuMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Private, 100% Offline Document Intelligence & Chat powered by Ollama</div>', unsafe_allow_html=True)

active_scope = list(st.session_state.scoped_sources) if indexed_sources else []
if active_scope:
    st.markdown(
        f'<div class="scope-badge">🎯 Scoped to: {", ".join(active_scope)}</div>',
        unsafe_allow_html=True
    )

# Document Quick Actions
quick_action_request = None
if indexed_sources:
    with st.expander("⚡ Document Quick Actions", expanded=(len(st.session_state.messages) <= 1)):
        scope_label = "All Scoped Documents" if active_scope else "All Indexed Documents"
        target_options = [scope_label] + indexed_sources
        selected_target = st.selectbox(
            "Target Document",
            options=target_options,
            key="quick_action_target",
            help="Run a 1-click analysis on a specific file or your active document scope."
        )
        qa_cols = st.columns(len(QUICK_ACTIONS))
        for col, (action_key, action_spec) in zip(qa_cols, QUICK_ACTIONS.items()):
            with col:
                if st.button(action_spec["button"], key=f"qa_btn_{action_key}", use_container_width=True):
                    target_sources = active_scope if selected_target == scope_label else [selected_target]
                    quick_action_request = {
                        "user_display": f"{action_spec['button']}: **{selected_target}**",
                        "instruction": action_spec["instruction"],
                        "target_sources": target_sources,
                    }

# Quick Suggestion Pills
if len(st.session_state.messages) <= 1:
    st.markdown("##### 💡 Suggested Questions:")
    col1, col2, col3 = st.columns(3)
    preset_query = None
    with col1:
        if st.button("🔍 What is Retrieval-Augmented Generation?", use_container_width=True):
            preset_query = "What is Retrieval-Augmented Generation and what are its key phases?"
    with col2:
        if st.button("⚖️ Compare Llama 3 and Mistral architectures", use_container_width=True):
            preset_query = "Compare Llama 3 and Mistral architectures based on the handbook."
    with col3:
        if st.button("🔐 What are the privacy advantages of local LLMs?", use_container_width=True):
            preset_query = "What are the privacy and security advantages of running local LLMs?"
else:
    preset_query = None

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources"))

# User Chat Input
chat_input_query = st.chat_input("Ask a question about your documents or any topic...") or preset_query

if quick_action_request or chat_input_query:
    has_docs = len(st.session_state.vector_store.chunks) > 0
    sources_metadata = []

    if quick_action_request:
        user_display = quick_action_request["user_display"]
        context_str, sources_metadata = st.session_state.vector_store.build_document_context(
            source_names=quick_action_request["target_sources"]
        )
        augmented_prompt = (
            f"{quick_action_request['instruction']}\n\n"
            f"--- DOCUMENT EXCERPTS ---\n"
            f"{context_str}\n"
            f"--- END OF EXCERPTS ---"
        )
    else:
        user_display = chat_input_query
        retrieved_results = []
        if has_docs:
            retrieved_results = st.session_state.vector_store.search(
                query=chat_input_query,
                top_k=top_k_chunks,
                ollama_client=client if is_connected else None,
                source_filter=active_scope or None
            )
            for chunk, score in retrieved_results:
                sources_metadata.append({
                    "source": chunk["metadata"].get("source", "Unknown"),
                    "page": chunk["metadata"].get("page", None),
                    "score": score,
                    "text": chunk["text"]
                })

        if has_docs and retrieved_results:
            context_str = st.session_state.vector_store.format_context_for_prompt(retrieved_results)
            augmented_prompt = f"""Use the following retrieved context from uploaded documents to answer the user's question. 
Always cite the source document name and page/section when referencing facts from the context.
If the answer is not contained within the context, state that clearly before answering from general knowledge.

--- RETRIEVED CONTEXT ---
{context_str}
--- END OF CONTEXT ---

User Question: {chat_input_query}"""
        else:
            augmented_prompt = chat_input_query

    # 1. Append User Message
    st.session_state.messages.append({
        "role": "user",
        "content": user_display,
        "sources": []
    })

    with st.chat_message("user"):
        st.markdown(user_display)

    # 2. Generate Assistant Response
    with st.chat_message("assistant"):
        if not is_connected:
            err_msg = (
                "⚠️ **Ollama is not running.**\n\n"
                "Please start Ollama to generate an AI answer:\n"
                "1. Open PowerShell or Command Prompt\n"
                "2. Run `ollama serve`\n"
                "3. Make sure you have pulled a model (e.g. `ollama pull llama3`)\n\n"
                "*Retrieved document context was prepared and will be sent once Ollama is active.*"
            )
            st.warning(err_msg)
            render_sources(sources_metadata)
            st.session_state.messages.append({
                "role": "assistant",
                "content": err_msg,
                "sources": sources_metadata
            })
        else:
            # Build conversation history for Ollama chat
            chat_payload_messages = []
            for m in st.session_state.messages[:-1]:
                chat_payload_messages.append({"role": m["role"], "content": m["content"]})
            chat_payload_messages.append({"role": "user", "content": augmented_prompt})

            # Stream response
            response_placeholder = st.empty()
            full_response = ""

            try:
                for token in client.stream_chat(
                    model=model_name,
                    messages=chat_payload_messages,
                    temperature=temperature,
                    top_p=top_p,
                    system_prompt=system_instruction
                ):
                    full_response += token
                    response_placeholder.markdown(full_response + "▌")

                response_placeholder.markdown(full_response)
                render_sources(sources_metadata)

                # Store into history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources_metadata
                })

            except Exception as e:
                err_text = f"❌ Error during generation: {e}"
                st.error(err_text)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_text,
                    "sources": sources_metadata
                })

# 🧠 DocuMind AI: Local Document Intelligence with Ollama

**DocuMind AI** is a 100% private, offline-first AI document assistant built using **Ollama** and **Streamlit**. It lets you chat with your PDFs, Word documents, text files, and research notes directly on your local machine—zero data sent to the cloud, zero API subscription costs.

---

## 🌟 Key Features

- **🔒 100% Private & Offline**: All LLM inference and document indexing runs locally on your hardware via Ollama.
- **📄 Multi-Format Ingestion**: Upload and parse **PDF**, **DOCX** (Word), **TXT**, **Markdown (.md)**, **CSV**, and **JSON** files.
- **⚡ Hybrid RAG Engine**:
  - **Okapi BM25 Lexical Search**: Instant keyword matching with document length normalization.
  - **Dense Semantic Embeddings**: Vector similarity scoring with Ollama embedding models or cosine ranking.
  - **Context-Aware Chunking**: Intelligent recursive paragraph and sentence chunking with overlap.
- **💬 Real-Time Streaming Chat**: Responses stream token-by-token directly in the Streamlit UI.
- **🔍 Source Citations**: Every generated answer includes an expandable breakdown showing the exact retrieved text passages, match scores, source filenames, and page numbers.
- **🎛️ Dynamic Sidebar Controls**:
  - Live Ollama connection health check with version detector.
  - Model switcher (supports any model pulled into Ollama: `llama3`, `mistral`, `phi3`, `gemma2`, `qwen2.5`, etc.).
  - Fine-grained controls for Temperature, Top-P, Chunk Size, Overlap, and Top-K retrieval count.
  - Custom system prompt editor.
- **🧪 Built-in Demo Samples**: Includes pre-loaded sample guides (AI Field Guide and Quantum Computing Primer) so you can test immediately without uploading your own files.

---

## 🏗️ System Architecture

```
┌────────────────────────────────────────────────────────┐
│                   Streamlit Web UI                     │
│         (Document Upload, Chat Stream, Citations)      │
└───────────────────────────┬────────────────────────────┘
                            │
               ┌────────────┴────────────┐
               ▼                         ▼
   ┌───────────────────────┐ ┌───────────────────────┐
   │    Document Loader    │ │      Chat Manager     │
   │  (PDF, DOCX, TXT, MD) │ │   (History & Prompts) │
   └───────────┬───────────┘ └───────────┬───────────┘
               │                         │
               ▼                         ▼
   ┌───────────────────────┐ ┌───────────────────────┐
   │   Recursive Chunker   │ │    Augmented Prompt   │
   │  (Size + Overlap)     │ │   Context + Question  │
   └───────────┬───────────┘ └───────────┬───────────┘
               │                         │
               ▼                         ▼
   ┌───────────────────────┐ ┌───────────────────────┐
   │     Vector Store      │ │    Ollama Local LLM   │
   │  (BM25 + Dense Score) │─┼─► (Llama 3 / Mistral) │
   └───────────────────────┘ └───────────────────────┘
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- **Python 3.10 or 3.11** installed.
- **Ollama** installed from [ollama.com](https://ollama.com).

### 2. Pull an Ollama Model
Open PowerShell or Command Prompt and download an AI model of your choice:

```powershell
# Meta's Llama 3 (recommended general purpose model)
ollama pull llama3

# Or Mistral
ollama pull mistral

# Or Microsoft Phi-3 (compact and fast for lower-spec machines)
ollama pull phi3
```

### 3. Start the Ollama Service
Ensure the Ollama server is running:

```powershell
ollama serve
```
*(If Ollama is already running in your Windows taskbar tray, you're all set!)*

### 4. Launch DocuMind AI
Simply run the included `run.bat` or run via command line:

```powershell
python -m streamlit run app.py
```

The application will automatically launch in your browser at:
👉 **`http://localhost:8501`**

---

## 📂 Project Directory Structure

```
Anti gravity project/
├── app.py                   # Streamlit web application & UI
├── rag_engine.py            # RAG chunking, BM25 indexer, and vector store
├── document_loader.py       # File parsers for PDF, DOCX, TXT, and Markdown
├── ollama_client.py         # Ollama API client (streaming chat, models, embeddings)
├── sample_documents/        # Sample knowledge base documents for testing
│   ├── artificial_intelligence_handbook.md
│   └── quantum_computing_guide.txt
├── requirements.txt         # Python package dependencies
├── run.bat                  # 1-click Windows launcher
└── README.md                # Project documentation
```

---

## 💡 How to Use the App

1. **Check Connection**: Look at the sidebar status badge. If green (`🟢 Connected to Ollama`), your models are detected automatically.
2. **Select Your Model**: Choose your preferred model from the dropdown (e.g. `llama3:latest`).
3. **Add Knowledge**:
   - Click **🧪 Load Samples** to immediately index the built-in demo documents.
   - Or drag-and-drop your own PDF/Word files in the upload box.
4. **Chat & Query**:
   - Ask specific questions like *"What are the core phases of RAG?"* or *"Summarize section 2"*.
   - Watch the streaming response and open the **📚 View Retrieved Sources** dropdown to inspect the exact citations and relevance match scores.

---

## ☁️ Deploying to Render

This repository includes a `render.yaml` Blueprint for Render.

1. Push this project to a GitHub/GitLab repository.
2. In Render, click **New + → Blueprint** (or **Web Service**) and connect your repository.
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
3. **Connect Ollama:** Render web services do not run a local Ollama daemon by default. Set the `OLLAMA_HOST` environment variable in Render (or enter it in the sidebar **Ollama Server URL** field) to a reachable Ollama server URL (for example, a remote GPU/VPS Ollama endpoint or a tunnel to your local Ollama instance).

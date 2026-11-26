"""
RAG Engine for DocuMind AI.
Implements robust text chunking, BM25 keyword retrieval, dense vector similarity,
and hybrid ranking with source citations.
"""

import re
import math
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional
import numpy as np


def clean_text(text: str) -> str:
    """Normalize whitespace and strip unprintable characters."""
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Tokenize string into lowercase alphanumeric words."""
    return re.findall(r'\b[a-zA-Z0-9_]{2,}\b', text.lower())


def chunk_text(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 150,
    metadata: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks, respecting paragraphs and sentence boundaries.
    """
    text = clean_text(text)
    if not text:
        return []

    metadata = metadata or {}

    if len(text) <= chunk_size:
        return [{
            "text": text,
            "metadata": {**metadata, "chunk_index": 0}
        }]

    # Split by double newline (paragraphs) first
    paragraphs = re.split(r'\n{2,}', text)
    units = []
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(p) > chunk_size:
            # Split paragraph into sentences
            sentences = re.split(r'(?<=[.!?])\s+', p)
            units.extend([s.strip() for s in sentences if s.strip()])
        else:
            units.append(p)

    chunks = []
    current_chunk = ""
    chunk_idx = 0

    for unit in units:
        if not unit:
            continue
        if len(current_chunk) + len(unit) + 1 <= chunk_size:
            current_chunk = f"{current_chunk}\n{unit}" if current_chunk else unit
        else:
            if current_chunk:
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {**metadata, "chunk_index": chunk_idx}
                })
                chunk_idx += 1
                overlap = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else ""
                current_chunk = f"{overlap}\n{unit}".strip()
            else:
                chunks.append({
                    "text": unit[:chunk_size].strip(),
                    "metadata": {**metadata, "chunk_index": chunk_idx}
                })
                chunk_idx += 1
                current_chunk = unit[chunk_size - chunk_overlap:].strip()

    if current_chunk.strip():
        chunks.append({
            "text": current_chunk.strip(),
            "metadata": {**metadata, "chunk_index": chunk_idx}
        })

    return chunks


class BM25Index:
    """
    Self-contained, fast implementation of Okapi BM25 for ranking chunks.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lens: List[int] = []
        self.doc_freqs: Dict[str, int] = {}
        self.term_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}

    def fit(self, documents: List[str]):
        self.corpus_size = len(documents)
        if self.corpus_size == 0:
            return

        self.doc_lens = []
        self.doc_freqs = {}
        self.term_freqs = []

        total_len = 0
        for doc in documents:
            tokens = tokenize(doc)
            doc_len = len(tokens)
            self.doc_lens.append(doc_len)
            total_len += doc_len

            counts = Counter(tokens)
            self.term_freqs.append(counts)

            for term in counts.keys():
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0

        # Calculate IDF with Lucene/BM25 smoothing
        self.idf = {}
        for term, freq in self.doc_freqs.items():
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query: str) -> np.ndarray:
        if self.corpus_size == 0:
            return np.array([])

        q_tokens = tokenize(query)
        scores = np.zeros(self.corpus_size)

        for term in q_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for i, tf_dict in enumerate(self.term_freqs):
                tf = tf_dict.get(term, 0)
                if tf > 0:
                    doc_len = self.doc_lens[i]
                    num = tf * (self.k1 + 1.0)
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avg_doc_len or 1.0)))
                    scores[i] += idf_val * (num / denom)

        # Normalize scores to 0.0 - 1.0 range
        max_score = np.max(scores) if len(scores) > 0 else 0
        if max_score > 0:
            scores = scores / max_score
        return scores


class VectorStore:
    """
    Unified In-Memory Vector Store & Retrieval Engine.
    Combines BM25 lexical ranking and dense vector semantic similarity.
    """
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.bm25 = BM25Index()
        self.dense_embeddings: Optional[np.ndarray] = None
        self.embedding_model: Optional[str] = None

    def clear(self):
        self.chunks = []
        self.bm25 = BM25Index()
        self.dense_embeddings = None
        self.embedding_model = None

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        chunk_size: int = 700,
        chunk_overlap: int = 150,
        ollama_client = None,
        embed_model: Optional[str] = None
    ) -> int:
        """
        Chunk and index new documents into the store.
        """
        new_chunks = []
        for doc in documents:
            text = doc.get("text", "")
            meta = doc.get("metadata", {})
            doc_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap, metadata=meta)
            new_chunks.extend(doc_chunks)

        if not new_chunks:
            return 0

        self.chunks.extend(new_chunks)
        all_texts = [c["text"] for c in self.chunks]

        # 1. Fit BM25 Index
        self.bm25.fit(all_texts)

        # 2. Try Dense Embeddings if requested and client available
        if ollama_client and embed_model:
            try:
                embeddings_list = []
                for chunk in self.chunks:
                    emb = ollama_client.get_embedding(chunk["text"], model=embed_model)
                    if emb:
                        embeddings_list.append(emb)
                    else:
                        break
                if len(embeddings_list) == len(self.chunks):
                    # Normalize embeddings for fast cosine similarity via dot product
                    arr = np.array(embeddings_list, dtype=np.float32)
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self.dense_embeddings = arr / norms
                    self.embedding_model = embed_model
            except Exception:
                self.dense_embeddings = None
                self.embedding_model = None

        return len(new_chunks)

    def get_sources(self) -> List[str]:
        """Return unique indexed source names in insertion order."""
        seen = set()
        sources = []
        for chunk in self.chunks:
            src = chunk.get("metadata", {}).get("source", "Unknown")
            if src not in seen:
                seen.add(src)
                sources.append(src)
        return sources

    def get_chunks_by_source(
        self, source_names: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Return chunks belonging to the given sources, or all chunks if empty/None."""
        if not source_names:
            return list(self.chunks)
        allowed = set(source_names)
        return [
            chunk for chunk in self.chunks
            if chunk.get("metadata", {}).get("source") in allowed
        ]

    def build_document_context(
        self,
        source_names: Optional[List[str]] = None,
        max_chars: int = 12000
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Build a representative context string and source metadata list for
        document-level quick actions (e.g. summarization, key takeaways).
        Evenly samples chunks across the document(s) when total length exceeds max_chars.
        """
        target_chunks = self.get_chunks_by_source(source_names)
        if not target_chunks:
            return "", []

        # Select chunks evenly across the target set so beginning, middle, and end are represented
        total_len = sum(len(c["text"]) for c in target_chunks)
        if total_len <= max_chars:
            selected_chunks = target_chunks
        else:
            avg_len = max(total_len / len(target_chunks), 1.0)
            target_count = max(1, int(max_chars / avg_len))
            step = len(target_chunks) / target_count
            indices = []
            seen_idx = set()
            for i in range(target_count):
                idx = min(int(i * step), len(target_chunks) - 1)
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    indices.append(idx)
            # Always include the final chunk for conclusion coverage if space allows
            if (len(target_chunks) - 1) not in seen_idx:
                indices.append(len(target_chunks) - 1)
            selected_chunks = [target_chunks[i] for i in indices]

        parts = []
        sources_meta = []
        running_chars = 0
        for i, chunk in enumerate(selected_chunks, 1):
            text = chunk["text"]
            if running_chars + len(text) > max_chars and parts:
                break
            meta = chunk.get("metadata", {})
            source = meta.get("source", "Document")
            page = meta.get("page")
            loc = f", Page {page}" if page else ""
            parts.append(f"[Excerpt {i}: {source}{loc}]\n{text}")
            sources_meta.append({
                "source": source,
                "page": page,
                "score": 1.0,
                "text": text
            })
            running_chars += len(text)

        return "\n\n---\n\n".join(parts), sources_meta

    def search(
        self,
        query: str,
        top_k: int = 4,
        ollama_client = None,
        source_filter: Optional[List[str]] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Execute hybrid search and return top-k chunks with relevance scores.
        Optionally restricts search to chunks whose metadata['source'] is in source_filter.
        """
        if not self.chunks or not query.strip():
            return []

        num_chunks = len(self.chunks)
        if source_filter:
            allowed = set(source_filter)
            candidate_indices = [
                i for i, chunk in enumerate(self.chunks)
                if chunk.get("metadata", {}).get("source") in allowed
            ]
        else:
            candidate_indices = list(range(num_chunks))

        if not candidate_indices:
            return []

        top_k = min(top_k, len(candidate_indices))

        # 1. Lexical BM25 score
        bm25_scores = self.bm25.score(query)

        # 2. Dense Semantic score
        dense_scores = np.zeros(num_chunks)
        has_dense = False

        if self.dense_embeddings is not None and ollama_client and self.embedding_model:
            q_emb = ollama_client.get_embedding(query, model=self.embedding_model)
            if q_emb:
                q_vec = np.array(q_emb, dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                    # Dot product with normalized matrix gives cosine similarities
                    dense_scores = np.dot(self.dense_embeddings, q_vec)
                    # Normalize dense scores from [-1, 1] to [0, 1]
                    dense_scores = np.clip((dense_scores + 1.0) / 2.0, 0.0, 1.0)
                    has_dense = True

        # Combine
        if has_dense:
            combined = 0.65 * dense_scores + 0.35 * bm25_scores
        else:
            combined = bm25_scores

        ranked_indices = sorted(
            candidate_indices,
            key=lambda idx: float(combined[idx]),
            reverse=True
        )[:top_k]

        results = []
        for idx in ranked_indices:
            score = float(combined[idx])
            results.append((self.chunks[idx], score))

        return results

    def format_context_for_prompt(self, search_results: List[Tuple[Dict[str, Any], float]]) -> str:
        """
        Build structured context string to inject into LLM system or user prompt.
        """
        if not search_results:
            return "No relevant context found."

        parts = []
        for i, (chunk, score) in enumerate(search_results, 1):
            source = chunk["metadata"].get("source", "Document")
            page = chunk["metadata"].get("page")
            loc = f", Page {page}" if page else ""
            parts.append(
                f"[Source {i}: {source}{loc} (Match Score: {score:.2f})]\n"
                f"{chunk['text']}"
            )
        return "\n\n---\n\n".join(parts)

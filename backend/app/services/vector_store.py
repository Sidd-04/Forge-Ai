from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Optional

import numpy as np
from langchain_core.documents import Document as LCDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss  # type: ignore
except Exception:
    faiss = None  # type: ignore

from backend.app.config import get_settings
from backend.app.models.schemas import DocumentChunk

logger = logging.getLogger("forgeai.vector_store")

_st_model: Any = None
_st_model_name: str = ""
_st_failed: bool = False
_EMBEDDING_CACHE: dict[str, np.ndarray] = {}
_INDEX_CACHE: dict[str, "HybridVectorStore"] = {}


def _get_sentence_transformer(model_name: str) -> Any:
    global _st_model, _st_model_name, _st_failed
    if get_settings().forgeai_embedding_provider.lower() == "tfidf":
        return None
    if _st_failed:
        return None
    if _st_model is not None and _st_model_name == model_name:
        return _st_model
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer model: %s", model_name)
        try:
            _st_model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            _st_model = SentenceTransformer(model_name)
        _st_model_name = model_name
        return _st_model
    except Exception as exc:
        logger.warning("SentenceTransformer unavailable (%s); falling back to TF-IDF dense vectors.", exc)
        _st_failed = True
        return None


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


class HybridVectorStore:
    """FAISS dense vector index combined with lexical overlap scoring."""

    def __init__(self, embedding_model: Optional[str] = None) -> None:
        self.embedding_model = embedding_model or get_settings().forgeai_embedding_model
        self.chunks: list[DocumentChunk] = []
        self.index: Any = None
        self.dense_matrix: Optional[np.ndarray] = None
        self.tfidf: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Any = None
        self.using_dense: bool = False

    def _chunks_signature(self, chunks: list[DocumentChunk]) -> str:
        h = hashlib.sha256(self.embedding_model.encode("utf-8"))
        for c in chunks:
            h.update(c.chunk_id.encode("utf-8"))
            h.update(c.text.encode("utf-8"))
        return h.hexdigest()

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.lc_documents = [
            LCDocument(
                page_content=c.text,
                metadata={**c.metadata, "chunk_id": c.chunk_id, "doc_id": c.doc_id},
            )
            for c in chunks
        ]
        if not chunks:
            self.index = None
            return

        sig = self._chunks_signature(chunks)
        cached = _INDEX_CACHE.get(sig)
        if cached is not None:
            self.index = cached.index
            self.dense_matrix = cached.dense_matrix
            self.tfidf = cached.tfidf
            self.tfidf_matrix = cached.tfidf_matrix
            self.using_dense = cached.using_dense
            return

        texts = [c.text for c in chunks]
        model = _get_sentence_transformer(self.embedding_model)
        if model is not None:
            if sig in _EMBEDDING_CACHE:
                embs = _EMBEDDING_CACHE[sig]
            else:
                embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                embs = np.asarray(embs, dtype="float32")
                _EMBEDDING_CACHE[sig] = embs
            self.dense_matrix = embs
            if faiss is not None:
                dim = embs.shape[1]
                self.index = faiss.IndexFlatIP(dim)
                self.index.add(embs)
            self.using_dense = True
        else:
            self.using_dense = False

        # Always build TF-IDF for hybrid lexical precision (great for part numbers, codes, exact terms)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
        self.tfidf_matrix = self.tfidf.fit_transform(texts)
        _INDEX_CACHE[sig] = self

    def search(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.20,
        strategy: str = "hybrid_dense_bm25",
    ) -> list[dict[str, Any]]:
        if not self.chunks:
            return []

        n = len(self.chunks)
        dense_scores = np.zeros(n, dtype="float32")
        lexical_scores = np.zeros(n, dtype="float32")

        if self.using_dense and strategy != "lexical_only":
            model = _get_sentence_transformer(self.embedding_model)
            if model is not None:
                q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
                q_emb = np.asarray(q_emb, dtype="float32")
                if self.index is not None:
                    scores, indices = self.index.search(q_emb, n)
                    for score, idx in zip(scores[0], indices[0]):
                        if 0 <= idx < n:
                            dense_scores[idx] = max(0.0, float(score))
                elif self.dense_matrix is not None:
                    sims = (self.dense_matrix @ q_emb.T).ravel()
                    dense_scores = np.maximum(0.0, sims).astype("float32")

        if self.tfidf is not None and self.tfidf_matrix is not None:
            q_vec = self.tfidf.transform([query])
            sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            lexical_scores = np.asarray(sims, dtype="float32")

        # Token overlap boost for exact identifiers (SKUs, policy codes)
        q_tokens = _tokenize(query)
        token_boost = np.zeros(n, dtype="float32")
        if q_tokens:
            for i, c in enumerate(self.chunks):
                c_tokens = _tokenize(c.text)
                if c_tokens:
                    overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
                    token_boost[i] = float(overlap) * 0.25

        if self.using_dense and strategy == "dense_only":
            combined = dense_scores
        elif self.using_dense:
            combined = 0.60 * dense_scores + 0.25 * lexical_scores + token_boost
        else:
            combined = 0.70 * lexical_scores + token_boost

        ranked_indices = np.argsort(-combined)
        results: list[dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(combined[idx])
            if score < similarity_threshold and results:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "score": round(score, 4),
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                }
            )
        return results

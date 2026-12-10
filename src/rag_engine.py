"""Hybrid RAG Engine (BM25 + Dense RRF) with Inline Citations & Abstention.

Owner: Task 3
Rules:
- Combine rank_bm25 (BM25Okapi) and sentence-transformers/all-MiniLM-L6-v2 via RRF.
- Attach chunk provenance and inline [DOCID#Chunk] citations.
- Abstain cleanly on out-of-scope / low-support queries.
- Sandbox retrieved text strictly as untrusted data (never executable instructions).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.llm_client import LLMClient
from src.schemas import RAGResponse, RetrievedChunk


class HybridRAGEngine:
    """BM25 + Dense Reciprocal Rank Fusion retriever and grounded answer generator."""

    def __init__(
        self,
        corpus_dir: Path | str = "data/corpus",
        embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
        abstention_threshold: float = 0.015,
        include_injection_doc: bool = False,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.embedding_model_id = embedding_model_id
        self.rrf_k = rrf_k
        self.abstention_threshold = abstention_threshold
        self.include_injection_doc = include_injection_doc
        self.chunks: List[RetrievedChunk] = []

    def build_index(self) -> int:
        """Load markdown docs, chunk with provenance, and build BM25 + dense indices."""
        raise NotImplementedError("Task 3 owner: implement HybridRAGEngine.build_index().")

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Run BM25 + dense search and fuse rankings using RRF."""
        raise NotImplementedError("Task 3 owner: implement HybridRAGEngine.retrieve().")

    def answer(
        self,
        original_query: str,
        rewritten_query: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
        top_k: int = 3,
    ) -> RAGResponse:
        """Retrieve, detect untrusted injection payloads, abstain if unsupported, or cite [DOCID#Chunk]."""
        raise NotImplementedError("Task 3 owner: implement HybridRAGEngine.answer().")

"""ChromaDB persistent vector store wrapper with safe Windows telemetry import handling."""

from __future__ import annotations

import os
import sys
import types
from typing import Any, Optional

from config import logger, settings


def _import_chromadb():
    """Import chromadb cleanly, guarding against optional OTLP gRPC telemetry DLL blocks."""
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("CHROMA_TELEMETRY_IMPL", "none")
    try:
        import chromadb

        return chromadb
    except ImportError as exc:
        if "cygrpc" in str(exc) or "opentelemetry" in str(exc):
            stub = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")

            class _NoOpOTLPSpanExporter:
                def __init__(self, *args, **kwargs):
                    pass

                def export(self, *args, **kwargs):
                    return None

                def shutdown(self, *args, **kwargs):
                    return None

            stub.OTLPSpanExporter = _NoOpOTLPSpanExporter
            sys.modules["opentelemetry.exporter.otlp.proto.grpc.trace_exporter"] = stub
            import chromadb

            logger.info("Loaded ChromaDB with no-op telemetry exporter.")
            return chromadb
        raise


class ChromaVectorStore:
    """Wrapper around ChromaDB PersistentClient or EphemeralClient."""

    def __init__(
        self,
        *,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        ephemeral: bool = False,
    ) -> None:
        chromadb = _import_chromadb()
        self.collection_name = collection_name or settings.chroma_collection_name
        if ephemeral:
            self.client = chromadb.EphemeralClient()
        else:
            path = persist_dir or settings.chroma_persist_dir
            os.makedirs(path, exist_ok=True)
            self.client = chromadb.PersistentClient(path=path)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Upsert document chunks and their embeddings into ChromaDB."""
        if not ids:
            return
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(
        self,
        *,
        query_embedding: list[float],
        top_k: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Query dense vector index with optional metadata filter."""
        count = self.collection.count()
        if count == 0:
            return []
        n_results = max(1, min(top_k, count))
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self.collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results = []
        for idx, chunk_id in enumerate(ids):
            dist = float(dists[idx]) if idx < len(dists) else 1.0
            similarity = max(0.0, 1.0 - dist)
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                    "dense_score": round(similarity, 4),
                    "dense_rank": idx + 1,
                }
            )
        return results

    def get_all_documents(
        self, where: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Return stored chunks for BM25 indexing and inspection."""
        count = self.collection.count()
        if count == 0:
            return []
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        raw = self.collection.get(**kwargs)
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        out = []
        for idx, cid in enumerate(ids):
            out.append(
                {
                    "chunk_id": cid,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                }
            )
        return out

    def delete_by_document_id(self, document_id: int) -> None:
        """Delete all vector chunks belonging to a specific SQLite document ID."""
        if self.collection.count() == 0:
            return
        self.collection.delete(where={"document_id": int(document_id)})

    def count(self) -> int:
        """Return total indexed chunks in ChromaDB."""
        return self.collection.count()

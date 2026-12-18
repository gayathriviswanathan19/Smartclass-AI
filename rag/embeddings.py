"""Embedding generation via Google Gemini with deterministic offline fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from config import logger, settings

OFFLINE_EMBEDDING_DIM = 384


def _local_deterministic_embedding(text: str, dim: int = OFFLINE_EMBEDDING_DIM) -> list[float]:
    """Generate a normalized deterministic feature-hashing vector for offline/test use."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-zA-Z0-9\u0B80-\u0BFF]+", (text or "").lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    # Unigrams + bigrams for better lexical-semantic capture offline
    features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.0 + (0.25 if "_" in feat else 0.0)
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingProvider:
    """Provides Gemini embeddings when API key is set, with graceful local fallback."""

    def __init__(self, model_name: str | None = None, force_offline: bool = False) -> None:
        self.model_name = model_name or settings.gemini_embedding_model
        self.force_offline = force_offline
        self._client = None

    @property
    def using_gemini(self) -> bool:
        return (not self.force_offline) and settings.has_gemini_key

    @property
    def namespace_suffix(self) -> str:
        return "gemini" if self.using_gemini else "local"

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts."""
        cleaned = [t if t and t.strip() else " " for t in texts]
        if not cleaned:
            return []

        if self.using_gemini:
            try:
                client = self._get_client()
                result = client.models.embed_content(
                    model=self.model_name,
                    contents=list(cleaned),
                )
                embeddings = [list(e.values) for e in result.embeddings]
                if len(embeddings) == len(cleaned):
                    return embeddings
            except Exception as exc:
                logger.warning(
                    "Gemini embedding call failed (%s); falling back to local embeddings.",
                    exc,
                )

        return [_local_deterministic_embedding(t) for t in cleaned]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        vectors = self.embed_texts([query])
        return vectors[0] if vectors else _local_deterministic_embedding(query)

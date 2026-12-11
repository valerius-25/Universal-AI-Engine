"""Pluggable embedding service supporting Ollama, OpenAI-compatible API, and local deterministic vectors."""

from __future__ import annotations

import hashlib
import math
import re

import httpx

from app.config import Settings, get_settings

# Matches Latin, Cyrillic, and Armenian (Ա-Ֆ, ա-ֆ) words + digits
TOKEN_RE = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ\u0531-\u0556\u0561-\u0587]+")


class EmbeddingService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.dim = self.settings.embedding_dim

    async def embed(self, text: str) -> list[float]:
        provider = (self.settings.embedding_provider or "local_hash").lower()
        if provider == "ollama" and self.settings.ollama_embedding_model:
            try:
                return await self._embed_ollama(text)
            except Exception:
                return self.embed_local_hash(text)
        if provider == "openai_compatible" and self.settings.cloud_llm_api_key:
            try:
                return await self._embed_openai(text)
            except Exception:
                return self.embed_local_hash(text)
        return self.embed_local_hash(text)

    async def _embed_ollama(self, text: str) -> list[float]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/embeddings"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                url,
                json={"model": self.settings.ollama_embedding_model, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding") or []
        return self._fit_dim([float(x) for x in vec])

    async def _embed_openai(self, text: str) -> list[float]:
        url = f"{self.settings.cloud_llm_base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {self.settings.cloud_llm_api_key}"}
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={"model": "text-embedding-3-small", "input": text},
            )
            resp.raise_for_status()
            vec = resp.json()["data"][0]["embedding"]
        return self._fit_dim([float(x) for x in vec])

    def embed_local_hash(self, text: str) -> list[float]:
        """Deterministic L2-normalized dense vector using word tokens + character 3-grams.

        Works out-of-the-box for both Russian and English without external downloads.
        """
        vec = [0.0] * self.dim
        normalized = (text or "").lower()
        tokens = TOKEN_RE.findall(normalized)
        if not tokens:
            return vec

        # Word unigrams (higher weight) + character 3-grams (morphological tolerance for RU/EN)
        for token in tokens:
            self._accumulate(vec, f"w:{token}", weight=2.0)
            if len(token) >= 4:
                self._accumulate(vec, f"p:{token[:4]}", weight=1.2)
            padded = f"^{token}$"
            for i in range(max(0, len(padded) - 2)):
                trigram = padded[i : i + 3]
                self._accumulate(vec, f"g:{trigram}", weight=0.5)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]
        return vec

    def _accumulate(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _fit_dim(self, vec: list[float]) -> list[float]:
        if len(vec) == self.dim:
            return vec
        if len(vec) > self.dim:
            trimmed = vec[: self.dim]
        else:
            trimmed = vec + [0.0] * (self.dim - len(vec))
        norm = math.sqrt(sum(v * v for v in trimmed))
        return [v / norm for v in trimmed] if norm > 0 else trimmed


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)

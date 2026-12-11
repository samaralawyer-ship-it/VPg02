"""Эмбеддинги через ProxyAPI (OpenAI-совместимый API)."""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Не удалось получить вектор."""


class EmbeddingClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        dimension: int,
        timeout: float = 60.0,
        retries: int = 1,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout = timeout
        self.retries = max(0, retries)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Векторы для списка текстов. Порядок сохраняется."""
        if not texts:
            return []

        cleaned = [text.strip() for text in texts]
        if any(not text for text in cleaned):
            raise ValueError("пустой текст нельзя отправлять в эмбеддинги")

        payload = {"model": self.model, "input": cleaned}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error = EmbeddingError("запрос не выполнен")

        for attempt in range(self.retries + 1):
            try:
                response = httpx.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
            except httpx.HTTPError as exc:
                last_error = EmbeddingError(f"сеть: {exc}")
            else:
                if response.status_code == 200:
                    data = response.json()
                    vectors = [item["embedding"] for item in data.get("data", [])]
                    validate_vectors(vectors, self.dimension, len(cleaned))
                    return vectors
                last_error = EmbeddingError(f"{response.status_code}: {response.text[:200]}")
                if response.status_code != 429 and response.status_code < 500:
                    raise last_error
            if attempt < self.retries:
                time.sleep(1.0)

        raise last_error

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


def validate_vectors(vectors: list[list[float]], dimension: int, expected: int) -> None:
    """Проверка, что векторы той же размерности и в нужном количестве."""
    if len(vectors) != expected:
        raise EmbeddingError(f"получено {len(vectors)} векторов вместо {expected}")
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingError(
                f"размерность вектора {len(vector)}, ожидали {dimension}. "
                "Проверьте EMBEDDING_MODEL и EMBEDDING_DIM"
            )
"""Работа с Pinecone: индекс, загрузка, поиск."""

from __future__ import annotations

import logging
import time

from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


class StoreError(RuntimeError):
    """Проблема с индексом или данными."""


def connect(api_key: str) -> Pinecone:
    return Pinecone(api_key=api_key)


def index_names(client: Pinecone) -> list[str]:
    return [item["name"] for item in client.list_indexes()]


def ensure_index(
    client: Pinecone,
    name: str,
    dimension: int,
    cloud: str = "aws",
    region: str = "us-east-1",
    wait_seconds: int = 60,
) -> dict:
    """Создать индекс, если его нет, и дождаться готовности."""
    if name not in index_names(client):
        client.create_index(
            name=name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        logger.info("индекс %s создан", name)

    deadline = time.time() + wait_seconds
    while True:
        info = client.describe_index(name)
        ready = getattr(info.status, "ready", None)
        if ready is True or ready is None:
            break
        if time.time() > deadline:
            raise StoreError(f"индекс {name} не стал готовым за {wait_seconds} с")
        time.sleep(2.0)

    return {
        "name": info.name,
        "dimension": info.dimension,
        "metric": info.metric,
        "host": getattr(info, "host", ""),
    }


def build_records(phrases: list[dict], vectors: list[list[float]]) -> list[dict]:
    """Собрать записи для upsert: id + вектор + метаданные (текст кладём в metadata)."""
    if len(phrases) != len(vectors):
        raise StoreError(f"фраз {len(phrases)}, а векторов {len(vectors)}")

    records = []
    for phrase, vector in zip(phrases, vectors):
        records.append(
            {
                "id": phrase["id"],
                "values": vector,
                "metadata": {"text": phrase["text"], **phrase.get("metadata", {})},
            }
        )
    return records


def upsert_records(index, records: list[dict], namespace: str, batch_size: int = 20) -> int:
    for start in range(0, len(records), batch_size):
        index.upsert(vectors=records[start : start + batch_size], namespace=namespace)
    return len(records)


def search(index, vector: list[float], namespace: str, top_k: int = 3) -> list[dict]:
    result = index.query(
        vector=vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )
    return [
        {
            "id": match["id"],
            "score": float(match["score"]),
            "text": (match.get("metadata") or {}).get("text", ""),
            "topic": (match.get("metadata") or {}).get("topic", ""),
        }
        for match in result.get("matches", [])
    ]


def describe(index) -> dict:
    stats = index.describe_index_stats()
    return {
        "vectors": int(stats.total_vector_count),
        "namespaces": list((stats.namespaces or {}).keys()),
    }


def format_hits(hits: list[dict]) -> str:
    """Текст для консоли: id, score, тема, фраза."""
    lines = []
    for position, hit in enumerate(hits, start=1):
        lines.append(
            f"  {position}. {hit['id']}  score={hit['score']:.3f}  [{hit.get('topic', '')}]\n"
            f"     {hit['text']}"
        )
    return "\n".join(lines)
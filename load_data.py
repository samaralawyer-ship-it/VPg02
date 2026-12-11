"""Загрузка фраз в Pinecone."""

from __future__ import annotations

import logging
import sys

from config import settings
from embeddings import EmbeddingClient
from phrases import PHRASES
from store import build_records, connect, describe, ensure_index, upsert_records

BATCH = 8


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings.require()

    client = connect(settings.pinecone_api_key)
    ensure_index(client, settings.index_name, settings.embedding_dim, settings.cloud, settings.region)
    index = client.Index(settings.index_name)

    embedder = EmbeddingClient(
        api_key=settings.proxyapi_key,
        base_url=settings.llm_base_url,
        model=settings.embedding_model,
        dimension=settings.embedding_dim,
    )

    print(f"фраз к загрузке: {len(PHRASES)}")

    vectors: list[list[float]] = []
    for start in range(0, len(PHRASES), BATCH):
        chunk = PHRASES[start : start + BATCH]
        batch_vectors = embedder.embed([item["text"] for item in chunk])
        vectors.extend(batch_vectors)
        print(f"  векторы {start + 1}–{start + len(chunk)}: размерность {len(batch_vectors[0])}")

    records = build_records(PHRASES, vectors)
    saved = upsert_records(index, records, settings.namespace)

    stats = describe(index)
    print(f"\nзагружено записей: {saved}")
    print(f"в индексе: {stats['vectors']} векторов, namespaces: {stats['namespaces']}")

    if stats["vectors"] < len(PHRASES):
        print("ВНИМАНИЕ: векторов меньше, чем фраз")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
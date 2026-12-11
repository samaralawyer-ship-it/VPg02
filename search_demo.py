"""Пять запросов к векторной памяти."""

from __future__ import annotations

import logging
import sys

from config import settings
from embeddings import EmbeddingClient
from phrases import QUERIES
from store import connect, ensure_index, format_hits, search


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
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

    print("=" * 78)
    print(f"ПОИСК ПО СМЫСЛУ: индекс {settings.index_name}, namespace {settings.namespace}")
    print("=" * 78)

    best_scores: list[tuple[str, float]] = []
    for number, query in enumerate(QUERIES, start=1):
        vector = embedder.embed_one(query)
        hits = search(index, vector, settings.namespace, top_k=3)
        top = hits[0]["score"] if hits else 0.0
        best_scores.append((query, top))

        print(f"\n{number}. Запрос: «{query}»")
        print(format_hits(hits) if hits else "  ничего не найдено")
        print(f"  лучший score: {top:.3f}")

    print("\n" + "=" * 78)
    print("СВОДКА")
    print("=" * 78)
    for query, score in best_scores:
        print(f"  {score:.3f}  {query}")

    if best_scores:
        off_topic = best_scores[-1][1]
        others = [score for _, score in best_scores[:-1]]
        print(
            f"\nзапрос вне темы: {off_topic:.3f}; "
            f"средний по теме: {sum(others) / len(others):.3f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
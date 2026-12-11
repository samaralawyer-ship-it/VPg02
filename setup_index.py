"""Создание индекса Pinecone и проверка параметров."""

from __future__ import annotations

import logging
import sys

from config import settings
from store import connect, ensure_index, index_names


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings.require()

    client = connect(settings.pinecone_api_key)
    print(f"индексы до запуска: {index_names(client) or 'нет'}")

    info = ensure_index(
        client,
        settings.index_name,
        settings.embedding_dim,
        cloud=settings.cloud,
        region=settings.region,
    )

    print("\nиндекс готов:")
    print(f"  имя:         {info['name']}")
    print(f"  размерность: {info['dimension']}")
    print(f"  метрика:     {info['metric']}")

    if info["dimension"] != settings.embedding_dim:
        print(f"\nОШИБКА: размерность индекса {info['dimension']} != EMBEDDING_DIM {settings.embedding_dim}")
        return 1
    if info["metric"] != "cosine":
        print(f"\nВНИМАНИЕ: метрика {info['metric']}, ожидали cosine")

    print(f"\nиндексы после запуска: {index_names(client)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
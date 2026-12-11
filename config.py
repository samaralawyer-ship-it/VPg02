"""Настройки проекта из .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    pinecone_api_key: str
    index_name: str
    cloud: str
    region: str
    namespace: str
    embedding_model: str
    embedding_dim: int
    proxyapi_key: str
    llm_base_url: str

    def require(self) -> None:
        if not self.pinecone_api_key:
            raise ValueError("в .env не задан PINECONE_API_KEY")
        if not self.proxyapi_key:
            raise ValueError("в .env не задан PROXYAPI_KEY")


settings = Settings(
    pinecone_api_key=os.getenv("PINECONE_API_KEY", "").strip(),
    index_name=os.getenv("PINECONE_INDEX", "memory-demo").strip(),
    cloud=os.getenv("PINECONE_CLOUD", "aws").strip(),
    region=os.getenv("PINECONE_REGION", "us-east-1").strip(),
    namespace=os.getenv("PINECONE_NAMESPACE", "tours").strip(),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
    embedding_dim=_get_int("EMBEDDING_DIM", 1536),
    proxyapi_key=os.getenv("PROXYAPI_KEY", "").strip(),
    llm_base_url=os.getenv("LLM_BASE_URL", "https://api.proxyapi.ru/openai/v1").rstrip("/"),
)
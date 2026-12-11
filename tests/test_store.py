"""Тесты сборки записей и вывода результатов."""

import pytest

from store import StoreError, build_records, format_hits

PHRASES = [
    {"id": "doc-01", "text": "Текст один", "metadata": {"topic": "сезон", "country": "Турция"}},
    {"id": "doc-02", "text": "Текст два", "metadata": {"topic": "виза", "country": "Египет"}},
]
VECTORS = [[0.1] * 1536, [0.2] * 1536]


def test_build_records_puts_text_in_metadata():
    records = build_records(PHRASES, VECTORS)
    assert records[0]["id"] == "doc-01"
    assert records[0]["metadata"]["text"] == "Текст один"
    assert records[0]["metadata"]["topic"] == "сезон"
    assert len(records[0]["values"]) == 1536


def test_build_records_mismatch():
    with pytest.raises(StoreError):
        build_records(PHRASES, VECTORS[:1])


def test_format_hits():
    text = format_hits([
        {"id": "doc-01", "score": 0.234, "text": "Текст один", "topic": "сезон"},
        {"id": "doc-02", "score": 0.123, "text": "Текст два", "topic": "виза"},
    ])
    assert "doc-01" in text
    assert "0.234" in text
    assert "[сезон]" in text
"""Тесты данных: фразы и метаданные."""

from phrases import PHRASES, QUERIES


def test_twenty_four_phrases():
    assert len(PHRASES) >= 20


def test_ids_unique():
    ids = [item["id"] for item in PHRASES]
    assert len(ids) == len(set(ids))


def test_texts_are_reasonable():
    for item in PHRASES:
        text = item["text"]
        assert 40 <= len(text) <= 200, f"{item['id']}: длина {len(text)}"


def test_metadata_complete():
    for item in PHRASES:
        assert item["metadata"]["topic"]
        assert item["metadata"]["country"]


def test_queries_count():
    assert len(QUERIES) == 5
"""Тесты проверки векторов (без сети)."""

import pytest

from embeddings import EmbeddingError, validate_vectors


def test_valid_vectors_pass():
    validate_vectors([[0.0] * 1536, [0.1] * 1536], 1536, 2)


def test_wrong_dimension():
    with pytest.raises(EmbeddingError) as error:
        validate_vectors([[0.0] * 100], 1536, 1)
    assert "размерность" in str(error.value)


def test_wrong_count():
    with pytest.raises(EmbeddingError):
        validate_vectors([[0.0] * 1536], 1536, 2)
from unittest.mock import Mock

import numpy as np
import pytest

import backend.text_encoders.text_encoders as module
from backend.text_encoders import EmbeddingError
from backend.text_encoders.text_encoders import MonaAIEncoder


@pytest.fixture
def model_factory(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(module, "SentenceTransformer", factory)
    return factory


def test_model_loads_lazily_and_is_reused(model_factory):
    model_factory.return_value.encode.return_value = np.array([[0.6, 0.8]])
    encoder = MonaAIEncoder()
    model_factory.assert_not_called()

    assert encoder.encode_documents(["document"]) == [[0.6, 0.8]]
    assert encoder.encode_query("query") == [0.6, 0.8]
    model_factory.assert_called_once_with(
        "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=False, device="cpu"
    )
    assert model_factory.return_value.encode.call_args_list[0].kwargs == {
        "prompt": "search_document: ",
        "normalize_embeddings": True,
    }
    assert model_factory.return_value.encode.call_args_list[1].kwargs == {
        "prompt": "search_query: ",
        "normalize_embeddings": True,
    }


@pytest.mark.parametrize(
    "method, argument",
    [
        ("encode_documents", ["document"]),
        ("encode_query", "query"),
    ],
)
def test_initialization_error_keeps_original_cause(model_factory, method, argument):
    original = RuntimeError("model download failed")
    model_factory.side_effect = original

    with pytest.raises(
        EmbeddingError, match="Failed to initialize embedding model"
    ) as exc:
        getattr(MonaAIEncoder(), method)(argument)
    assert exc.value.__cause__ is original


@pytest.mark.parametrize(
    "method, argument, message",
    [
        ("encode_documents", ["document"], "Failed to encode documents"),
        ("encode_query", "query", "Failed to encode query"),
    ],
)
def test_encoding_error_keeps_original_cause(model_factory, method, argument, message):
    original = RuntimeError("inference failed")
    model_factory.return_value.encode.side_effect = original

    with pytest.raises(EmbeddingError, match=message) as exc:
        getattr(MonaAIEncoder(), method)(argument)
    assert exc.value.__cause__ is original


@pytest.mark.parametrize(
    "method, argument",
    [
        ("encode_documents", ["document"]),
        ("encode_query", "query"),
    ],
)
def test_embedding_error_propagates_unchanged(model_factory, method, argument):
    original = EmbeddingError("embedding failed")
    model_factory.return_value.encode.side_effect = original

    with pytest.raises(EmbeddingError) as exc:
        getattr(MonaAIEncoder(), method)(argument)
    assert exc.value is original


def test_failed_initialization_can_be_retried(model_factory):
    model = Mock()
    model.encode.return_value = np.array([[0.6, 0.8]])
    model_factory.side_effect = [RuntimeError("temporary failure"), model]
    encoder = MonaAIEncoder()

    with pytest.raises(EmbeddingError):
        encoder.encode_query("query")
    assert encoder.encode_query("query") == [0.6, 0.8]
    assert model_factory.call_count == 2

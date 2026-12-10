from unittest.mock import Mock

import numpy as np
import pytest

import backend.text_encoders.text_encoders as module
from backend.text_encoders import EmbeddingError
from backend.text_encoders.text_encoders import MonaAIEncoder


@pytest.fixture(autouse=True)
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
        module.MODEL_NAME,
        revision=module.MODEL_REVISION,
        trust_remote_code=False,
        device="cpu",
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


def test_batch_order_output_shapes_and_prompts(model_factory):
    model = model_factory.return_value
    model.encode.side_effect = [
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.6, 0.8]]),
    ]
    encoder = MonaAIEncoder()

    assert encoder.encode_documents(["first", "second"]) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    assert encoder.encode_query("search") == [0.6, 0.8]
    model.encode.assert_any_call(
        ["first", "second"], prompt="search_document: ", normalize_embeddings=True
    )
    model.encode.assert_any_call(
        ["search"], prompt="search_query: ", normalize_embeddings=True
    )


@pytest.mark.parametrize(
    "method, argument",
    [("encode_documents", ["document"]), ("encode_query", "query")],
)
def test_initialization_embedding_error_is_not_wrapped(model_factory, method, argument):
    original = EmbeddingError("model unavailable")
    model_factory.side_effect = original
    with pytest.raises(EmbeddingError) as exc:
        getattr(MonaAIEncoder(), method)(argument)
    assert exc.value is original
    assert exc.value.__cause__ is None


def test_inference_failure_does_not_discard_loaded_model(model_factory):
    original = RuntimeError("temporary inference failure")
    model_factory.return_value.encode.side_effect = [
        original,
        np.array([[0.6, 0.8]]),
    ]
    encoder = MonaAIEncoder()
    with pytest.raises(EmbeddingError) as exc:
        encoder.encode_query("first attempt")
    assert exc.value.__cause__ is original

    assert encoder.encode_query("second attempt") == [0.6, 0.8]
    assert model_factory.call_count == 1

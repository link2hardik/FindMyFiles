"""Keep model initialization offline, including imports during test collection."""

import numpy as np
import pytest


class _WarmupOnlyModel:
    def encode(self, texts, *, prompt, normalize_embeddings):
        # Production config currently warms up the encoder at import time.
        # Only allow that call; runtime tests must supply their own model mocks.
        if (
            texts != ["warmup"]
            or prompt != "search_query: "
            or normalize_embeddings is not True
        ):
            raise AssertionError("Mock the encoder before running inference in tests")
        return np.array([[0.6, 0.8]])


def _offline_model_factory(*args, **kwargs):
    return _WarmupOnlyModel()


def pytest_configure(config):
    # Fixtures run too late: test_api imports backend.app during collection,
    # which imports config and triggers model warm-up.
    patches = pytest.MonkeyPatch()
    config.add_cleanup(patches.undo)
    patches.setenv("HF_HUB_OFFLINE", "1")
    patches.setenv("TRANSFORMERS_OFFLINE", "1")

    import backend.text_encoders.text_encoders as encoders

    patches.setattr(encoders, "SentenceTransformer", _offline_model_factory)

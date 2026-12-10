from sentence_transformers import SentenceTransformer
from .base_encoder import BaseEncoder, EmbeddingError
from functools import cached_property

DEVICE = "cpu"
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"


class MonaAIEncoder(BaseEncoder):
    @cached_property
    def encoder(self):
        try:
            return SentenceTransformer(
                MODEL_NAME,
                revision=MODEL_REVISION,
                trust_remote_code=False,
                device=DEVICE,
            )
        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(f"Failed to initialize embedding model: {e}") from e

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.encoder.encode(
                texts,
                prompt="search_document: ",
                normalize_embeddings=True,
            ).tolist()
        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(f"Failed to encode documents: {e}") from e

    def encode_query(self, query: str) -> list[float]:
        try:
            return self.encoder.encode(
                [query],
                prompt="search_query: ",
                normalize_embeddings=True,
            )[0].tolist()
        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(f"Failed to encode query: {e}") from e

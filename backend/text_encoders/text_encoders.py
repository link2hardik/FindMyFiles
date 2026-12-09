from sentence_transformers import SentenceTransformer
from .base_encoder import BaseEncoder, EmbeddingError
from functools import cached_property

DEVICE = "cpu"


class MonaAIEncoder(BaseEncoder):
    @cached_property
    def encoder(self):
        try:
            return SentenceTransformer(
                "nomic-ai/nomic-embed-text-v1.5",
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

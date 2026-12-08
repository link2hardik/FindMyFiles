import torch
from sentence_transformers import SentenceTransformer
from .base_encoder import BaseEncoder
from functools import cached_property

DEVICE = "cpu"

class MonaAIEncoder(BaseEncoder):
    @cached_property
    def encoder(self):
        return SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5",
            trust_remote_code=False,
            device = DEVICE
        )
    
    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(
            texts,
            prompt="search_document: ",
            normalize_embeddings=True,
        ).tolist()

    def encode_query(self, query: str) -> list[float]:
        return self.encoder.encode(
            [query],
            prompt="search_query: ",
            normalize_embeddings=True,
        )[0].tolist()
            
import torch
from sentence_transformers import SentenceTransformer
from .base_encoder import BaseEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class TextEncoder(BaseEncoder):
    def __init__(self, encoder = None):
        self.encoder = encoder
        if encoder is None:
            self.encoder = SentenceTransformer(
                "nomic-ai/nomic-embed-text-v1.5",
                trust_remote_code=False,
                device = DEVICE)
    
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
            


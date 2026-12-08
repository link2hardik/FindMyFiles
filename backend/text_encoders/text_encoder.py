import torch
from sentence_transformers import SentenceTransformer
from backend.text_encoders.base_encoder import BaseEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class TextEncoder(BaseEncoder):
    def __init__(self, encoder = None):
        self.encoder = encoder
        if encoder is None:
            self.encoder = SentenceTransformer(
                "jinaai/jina-embeddings-v2-small-en",
                trust_remote_code=True,
                device = DEVICE)
    
    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()

    def encode_query(self, query: str) -> list[float]:
        return self.encode_documents([query])[0]
            



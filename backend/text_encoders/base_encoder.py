from abc import abstractmethod, ABC


class EmbeddingError(Exception):
    """Raised when an embedding model cannot load or encode text."""


class BaseEncoder(ABC):
    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def encode_query(self, query: str) -> list[float]: ...

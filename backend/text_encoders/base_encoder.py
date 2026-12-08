from abc import abstractmethod, ABC

class BaseEncoder(ABC):
    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    @abstractmethod
    def encode_query(self, query: str) -> list[float]:
        ...
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class TokenCounter(Protocol):
    def __call__(self, text: str) -> int: ...


class DenseEncoder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, text) for text in texts])]


class TiktokenCounter:
    def __init__(self, encoding_name: str):
        import tiktoken

        self.encoding = tiktoken.get_encoding(encoding_name)

    def __call__(self, text: str) -> int:
        return len(self.encoding.encode(text or ""))


class LLMClient:
    def __init__(self, model: str, **options):
        self.model = model
        self.options = options

    def generate(self, prompt: str) -> str:
        raise NotImplementedError("connect LLMClient.generate to the LLM service in use")

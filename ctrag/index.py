from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

import numpy as np

from .models import Encoder
from .tree import CrossReferencedTree

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        frequencies = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(f.values()) for f in frequencies]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        document_frequency = Counter(term for f in frequencies for term in f)
        n = len(texts)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, f in enumerate(frequencies):
            for term, count in f.items():
                self.postings[term].append((position, count))

    def scores(self, query: str, allowed: Optional[set[int]] = None) -> dict[int, float]:
        result: dict[int, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for position, count in self.postings[term]:
                if allowed is not None and position not in allowed:
                    continue
                norm = 1 - self.b + self.b * self.lengths[position] / (self.average_length or 1.0)
                result[position] += idf * count * (self.k1 + 1) / (count + self.k1 * norm)
        return dict(result)


class HybridIndex:
    def __init__(self, tree: CrossReferencedTree, encoder: Encoder,
                 k1: float = 1.2, b: float = 0.75, rrf_constant: int = 60):
        self.tree = tree
        self.encoder = encoder
        self.rrf_constant = rrf_constant
        self.unit_ids = list(tree.units)
        self.position = {unit_id: i for i, unit_id in enumerate(self.unit_ids)}
        texts = [tree.index_text(unit_id) for unit_id in self.unit_ids]
        self.bm25 = BM25Index(texts, k1, b)
        self.embeddings = np.asarray(encoder.encode(texts), dtype=np.float32) if texts else np.zeros((0, 1), np.float32)
        self._queries: dict[str, np.ndarray] = {}

    def _query_vector(self, query: str) -> np.ndarray:
        if query not in self._queries:
            self._queries[query] = np.asarray(self.encoder.encode([query]), dtype=np.float32)[0]
        return self._queries[query]

    def sparse_ranking(self, query: str, allowed: Optional[set[int]] = None) -> list[int]:
        scores = self.bm25.scores(query, allowed)
        return sorted(scores, key=lambda i: (-scores[i], self.unit_ids[i]))

    def dense_ranking(self, query: str, allowed: Optional[set[int]] = None) -> list[int]:
        if not self.unit_ids:
            return []
        similarity = self.embeddings @ self._query_vector(query)
        positions = range(len(self.unit_ids)) if allowed is None else allowed
        return sorted(positions, key=lambda i: (-float(similarity[i]), self.unit_ids[i]))

    def search(self, query: str, top_n: int, within: Optional[Iterable[str]] = None) -> list[tuple[str, float]]:
        allowed = None if within is None else {self.position[u] for u in within if u in self.position}
        if allowed is not None and not allowed:
            return []
        fused: dict[int, float] = defaultdict(float)
        for ranking in (self.sparse_ranking(query, allowed), self.dense_ranking(query, allowed)):
            for rank, position in enumerate(ranking[: 2 * top_n], start=1):
                fused[position] += 1.0 / (self.rrf_constant + rank)
        ordered = sorted(fused, key=lambda i: (-fused[i], self.unit_ids[i]))[:top_n]
        return [(self.unit_ids[i], fused[i]) for i in ordered]

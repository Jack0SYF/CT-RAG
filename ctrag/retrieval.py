from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .config import RetrievalConfig
from .index import HybridIndex
from .models import Reranker
from .tree import CrossReferencedTree

SEED_RETRIEVAL = "seed_retrieval"
CROSS_REFERENCE = "cross_reference_expansion"
STRUCTURAL = "structural_expansion"


@dataclass(frozen=True)
class Step:
    source: str
    target: str
    kind: str
    depth: int
    mention: str = ""


@dataclass
class Candidate:
    unit_id: str
    score: float
    relevance: float
    origin: str
    referred_by: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    seeds: list[str]
    steps: list[Step]
    candidates: list[Candidate]

    @property
    def candidate_ids(self) -> list[str]:
        return [c.unit_id for c in self.candidates]


class CascadedRetriever:
    def __init__(self, tree: CrossReferencedTree, index: HybridIndex, reranker: Reranker, config: RetrievalConfig):
        self.tree = tree
        self.index = index
        self.reranker = reranker
        self.config = config

    def relevance(self, question: str, unit_ids: list[str]) -> dict[str, float]:
        scores = self.reranker.score(question, [self.tree.index_text(u) for u in unit_ids])
        return dict(zip(unit_ids, scores))

    def seed_retrieval(self, question: str) -> tuple[dict[str, float], list[str]]:
        fused = self.index.search(question, self.config.rerank_top_n)
        relevance = self.relevance(question, [unit_id for unit_id, _ in fused])
        ranked = sorted(relevance, key=lambda u: (-relevance[u], u))
        return relevance, ranked[: self.config.num_seeds]

    def select_nested_items(self, question: str, provision: str) -> list[str]:
        items = self.tree.descendants(provision)
        if not items:
            return []
        ranked = [unit_id for unit_id, _ in self.index.search(question, len(items), within=items)]
        limit = self.config.num_nested_items
        return ranked if limit is None else ranked[:limit]

    def expand(self, question: str, seeds: list[str]) -> list[Step]:
        config = self.config
        if not config.cross_reference_expansion or config.expansion_depth < 1:
            return []
        steps: list[Step] = []
        recorded: set[Step] = set()
        reached = set(seeds)
        added = 0
        visited: set[tuple[str, int]] = set()
        queue = deque((seed, 0) for seed in seeds)

        def admit(step: Step) -> bool:
            nonlocal added
            if step.target not in reached:
                if added >= config.max_expanded_units:
                    return False
                reached.add(step.target)
                added += 1
            if step not in recorded:
                recorded.add(step)
                steps.append(step)
            return True

        while queue:
            unit_id, depth = queue.popleft()
            if (unit_id, depth) in visited or depth >= config.expansion_depth:
                continue
            visited.add((unit_id, depth))
            for edge in self.tree.references_from(unit_id):
                target = edge.target_id
                if not admit(Step(unit_id, target, CROSS_REFERENCE, depth + 1, edge.mention)):
                    continue
                queue.append((target, depth + 1))
                if not config.structural_expansion or depth + 2 > config.expansion_depth:
                    continue
                for item in self.select_nested_items(question, target):
                    if admit(Step(target, item, STRUCTURAL, depth + 2)):
                        queue.append((item, depth + 2))
        return steps

    def rank(self, relevance: dict[str, float], seeds: list[str], steps: list[Step],
             direct_matches: set[str]) -> list[Candidate]:
        config = self.config
        order = sorted(relevance, key=lambda u: (-relevance[u], u))
        own = {unit_id: 1.0 / position for position, unit_id in enumerate(order, start=1)}
        score = dict(own)
        if config.path_aware_ranking:
            discount = {CROSS_REFERENCE: config.cross_reference_discount, STRUCTURAL: config.structural_discount}
            arrival = {(seed, 0): own[seed] for seed in seeds}
            for step in sorted(steps, key=lambda s: (s.depth, s.source, s.target)):
                preceding = arrival.get((step.source, step.depth - 1))
                if preceding is None:
                    continue
                value = max(own[step.target], discount[step.kind] * preceding)
                key = (step.target, step.depth)
                arrival[key] = max(arrival.get(key, 0.0), value)
                score[step.target] = max(score[step.target], value)
        ranked = sorted(score, key=lambda u: (-score[u], u))[: config.max_candidates]
        candidates = []
        for unit_id in ranked:
            incoming = sorted((s for s in steps if s.target == unit_id), key=lambda s: (s.depth, s.source))
            origin = SEED_RETRIEVAL if unit_id in direct_matches or not incoming else incoming[0].kind
            referred_by = list(dict.fromkeys(s.source for s in incoming if s.kind == CROSS_REFERENCE))
            candidates.append(Candidate(unit_id, score[unit_id], relevance[unit_id], origin, referred_by))
        return candidates

    def retrieve(self, question: str) -> RetrievalResult:
        relevance, seeds = self.seed_retrieval(question)
        direct_matches = set(relevance)
        steps = self.expand(question, seeds)
        expanded = [u for u in dict.fromkeys(s.target for s in steps) if u not in relevance]
        relevance.update(self.relevance(question, expanded))
        return RetrievalResult(seeds, steps, self.rank(relevance, seeds, steps, direct_matches))

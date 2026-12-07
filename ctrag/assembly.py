from __future__ import annotations

from dataclasses import dataclass, field

from .config import AssemblyConfig
from .models import TokenCounter
from .retrieval import Candidate
from .tree import CrossReferencedTree

CONTEXT_COMPLETION = "context_completion"
SEPARATOR = "\n\n"


@dataclass
class EvidenceUnit:
    citation: int
    unit_id: str
    origin: str
    text: str


@dataclass
class Evidence:
    units: list[EvidenceUnit] = field(default_factory=list)
    tokens: int = 0
    skipped: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return SEPARATOR.join(unit.text for unit in self.units)

    @property
    def unit_ids(self) -> list[str]:
        return [unit.unit_id for unit in self.units]

    @property
    def citation_map(self) -> dict[int, str]:
        return {unit.citation: unit.unit_id for unit in self.units}


class EvidenceAssembler:
    def __init__(self, tree: CrossReferencedTree, token_counter: TokenCounter, config: AssemblyConfig):
        self.tree = tree
        self.count = token_counter
        self.config = config

    def context(self, unit_id: str) -> list[str]:
        ancestors = self.tree.ancestors(unit_id)
        above = [a for i, a in enumerate(ancestors) if i == 0 or self.tree.introduces_list(a)]
        below = self.tree.children(unit_id) if self.tree.introduces_list(unit_id) else []
        return above + below

    def render(self, citation: int, unit_id: str, referred_by: list[str]) -> str:
        header = f"[{citation}] {self.tree.label(unit_id)}"
        if referred_by:
            sources = "; ".join(self.tree.label(source) for source in referred_by[:2])
            header += f" (cross-referenced from {sources})"
        return f"{header}\n{self.tree.content(unit_id)}"

    def assemble(self, candidates: list[Candidate]) -> Evidence:
        evidence = Evidence()
        referred_by = {candidate.unit_id: candidate.referred_by for candidate in candidates}
        delivered: set[str] = set()
        for candidate in candidates:
            group = [(candidate.unit_id, candidate.origin)]
            if self.config.context_completion:
                group += [(unit_id, CONTEXT_COMPLETION) for unit_id in self.context(candidate.unit_id)]
            new_units: list[EvidenceUnit] = []
            for unit_id, origin in group:
                if unit_id in delivered or any(unit.unit_id == unit_id for unit in new_units):
                    continue
                citation = len(evidence.units) + len(new_units) + 1
                text = self.render(citation, unit_id, referred_by.get(unit_id, []))
                new_units.append(EvidenceUnit(citation, unit_id, origin, text))
            if not new_units:
                continue
            tokens = self.count(SEPARATOR.join(unit.text for unit in evidence.units + new_units))
            if tokens > self.config.evidence_budget:
                evidence.skipped.append(candidate.unit_id)
                continue
            evidence.units.extend(new_units)
            evidence.tokens = tokens
            delivered.update(unit.unit_id for unit in new_units)
        return evidence

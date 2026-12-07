from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class Unit:
    unit_id: str
    document: str
    number: str
    unit_type: str = "clause"
    title: str = ""
    text: str = ""
    parent_id: Optional[str] = None
    order: int = 0


@dataclass(frozen=True)
class CrossReference:
    source_id: str
    mention: str
    target_id: str


def _record(cls, row: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{key: value for key, value in row.items() if key in names})


def read_jsonl(path: str) -> list[dict]:
    file = Path(path)
    if not file.is_file():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


class CrossReferencedTree:
    def __init__(self, units: Iterable[Unit], cross_references: Iterable[CrossReference]):
        self.units: dict[str, Unit] = {}
        for unit in sorted(units, key=lambda u: (u.document, u.order, u.unit_id)):
            self.units[unit.unit_id] = unit
        self._children: dict[str, list[str]] = defaultdict(list)
        for unit in self.units.values():
            if unit.parent_id in self.units:
                self._children[unit.parent_id].append(unit.unit_id)
        self.cross_references = [
            edge for edge in cross_references
            if edge.source_id in self.units and edge.target_id in self.units
        ]
        self._outgoing: dict[str, list[CrossReference]] = defaultdict(list)
        for edge in self.cross_references:
            self._outgoing[edge.source_id].append(edge)

    @classmethod
    def load(cls, units_path: str, cross_references_path: str) -> "CrossReferencedTree":
        units = [_record(Unit, row) for row in read_jsonl(units_path)]
        edges = [_record(CrossReference, row) for row in read_jsonl(cross_references_path)]
        return cls(units, edges)

    def __len__(self) -> int:
        return len(self.units)

    def __contains__(self, unit_id: str) -> bool:
        return unit_id in self.units

    def parent(self, unit_id: str) -> Optional[str]:
        parent_id = self.units[unit_id].parent_id
        return parent_id if parent_id in self.units else None

    def children(self, unit_id: str) -> list[str]:
        return list(self._children.get(unit_id, []))

    def ancestors(self, unit_id: str) -> list[str]:
        result = []
        current = self.parent(unit_id)
        while current is not None and current not in result:
            result.append(current)
            current = self.parent(current)
        return result

    def descendants(self, unit_id: str) -> list[str]:
        result = []
        for child in self.children(unit_id):
            result.append(child)
            result.extend(self.descendants(child))
        return result

    def references_from(self, unit_id: str) -> list[CrossReference]:
        return list(self._outgoing.get(unit_id, []))

    def label(self, unit_id: str) -> str:
        unit = self.units[unit_id]
        return f"{unit.document} {unit.number}".strip()

    def heading(self, unit_id: str) -> str:
        unit = self.units[unit_id]
        return f"{unit.number} {unit.title}".strip()

    def heading_path(self, unit_id: str) -> str:
        parts = [self.units[unit_id].document]
        parts.extend(self.heading(a) for a in reversed(self.ancestors(unit_id)))
        return " > ".join(p for p in parts if p)

    def content(self, unit_id: str) -> str:
        unit = self.units[unit_id]
        return "\n".join(p for p in (unit.title, unit.text) if p)

    def index_text(self, unit_id: str) -> str:
        unit = self.units[unit_id]
        return "\n".join(p for p in (self.heading_path(unit_id), self.heading(unit_id), unit.text) if p)

    def introduces_list(self, unit_id: str) -> bool:
        return bool(self._children.get(unit_id)) and self.units[unit_id].text.rstrip().endswith(":")

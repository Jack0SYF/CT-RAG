from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .assembly import Evidence
from .models import LLM

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


@dataclass
class Answer:
    text: str
    cited_units: list[str] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)


def load_prompt(path: str) -> str:
    file = Path(path)
    template = file.read_text(encoding="utf-8") if file.is_file() else ""
    if not template.strip():
        raise ValueError(f"prompt template is empty: {path}")
    return template


def fill_prompt(template: str, **values: str) -> str:
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


def parse_citations(answer: str, citation_map: dict[int, str]) -> tuple[list[str], list[int]]:
    numbers = [int(n) for group in _CITATION.findall(answer or "") for n in re.split(r"\s*[,;]\s*", group)]
    cited, invalid = [], []
    for number in dict.fromkeys(numbers):
        if number in citation_map:
            cited.append(citation_map[number])
        else:
            invalid.append(number)
    return list(dict.fromkeys(cited)), invalid


class AnswerGenerator:
    def __init__(self, llm: LLM, template: str):
        self.llm = llm
        self.template = template

    def prompt(self, question: str, evidence: Evidence) -> str:
        return fill_prompt(self.template, evidence=evidence.text, question=question)

    def answer(self, question: str, evidence: Evidence) -> Answer:
        text = self.llm.generate(self.prompt(question, evidence))
        cited, invalid = parse_citations(text, evidence.citation_map)
        return Answer(text, cited, invalid)

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class PathsConfig:
    units: str = "data/knowledge_base/units.jsonl"
    cross_references: str = "data/knowledge_base/cross_references.jsonl"
    questions: str = "data/questions/questions.jsonl"
    answer_prompt: str = "prompts/answer_generation.txt"
    judge_prompt: str = "prompts/judge.txt"
    output_dir: str = "outputs"


@dataclass
class ModelsConfig:
    embedding: str = "BAAI/bge-m3"
    reranker: str = "BAAI/bge-reranker-v2-m3"
    tokenizer: str = "o200k_base"
    generator: str = ""
    judge: str = ""


@dataclass
class RetrievalConfig:
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_constant: int = 60
    rerank_top_n: int = 72
    num_seeds: int = 10
    num_nested_items: Optional[int] = 6
    expansion_depth: int = 2
    cross_reference_discount: float = 0.95
    structural_discount: float = 0.90
    max_expanded_units: int = 48
    max_candidates: int = 60
    cross_reference_expansion: bool = True
    structural_expansion: bool = True
    path_aware_ranking: bool = True


@dataclass
class AssemblyConfig:
    evidence_budget: int = 4000
    context_completion: bool = True


@dataclass
class GenerationConfig:
    runs: int = 3


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    assembly: AssemblyConfig = field(default_factory=AssemblyConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def updated(self, overrides: Optional[dict]) -> "Config":
        config = copy.deepcopy(self)
        _apply(config, overrides or {})
        return config


def _apply(target: Any, values: dict) -> None:
    names = {f.name for f in fields(target)}
    for key, value in values.items():
        if key not in names:
            raise KeyError(f"unknown configuration key: {key}")
        current = getattr(target, key)
        if is_dataclass(current):
            _apply(current, value or {})
        else:
            setattr(target, key, value)


def nested(dotted_key: str, value: Any) -> dict:
    result: Any = value
    for part in reversed(dotted_key.split(".")):
        result = {part: result}
    return result


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> Config:
    config = Config()
    if path:
        _apply(config, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    _apply(config, overrides or {})
    return config

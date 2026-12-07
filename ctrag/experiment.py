from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import yaml

from .config import Config, load_config, nested
from .evaluation import AnswerJudge, mean_sd, score_generation, score_retrieval, summarize
from .pipeline import CTRAG
from .tree import read_jsonl


def load_questions(path: str) -> list[dict]:
    questions = read_jsonl(path)
    if not questions:
        raise ValueError(f"question set is empty: {path}")
    return questions


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def run(system: CTRAG, questions: list[dict], output_dir: str, generate: bool = True) -> Path:
    output = Path(output_dir)
    runs = system.config.generation.runs if generate else 1
    rows: list[list[dict]] = [[] for _ in range(runs)]
    for question in questions:
        result, evidence = system.retrieve(question["question"])
        record = system.record(question["question"], result, evidence, question["question_id"])
        for index in range(runs):
            row = dict(record)
            if generate:
                row.update(system.generate(question["question"], evidence))
            rows[index].append(row)
    for index, run_rows in enumerate(rows, start=1):
        write_jsonl(output / f"run_{index}.jsonl", run_rows)
    (output / "config.json").write_text(json.dumps(system.config.to_dict(), indent=2), encoding="utf-8")
    return output


def load_suite(path: str) -> tuple[Config, dict[str, dict]]:
    suite = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    config = load_config(suite.get("base"))
    variants: dict[str, dict] = dict(suite.get("variants") or {})
    for key, values in (suite.get("grid") or {}).items():
        for value in values:
            label = "unlimited" if value is None else value
            variants[f"{key.split('.')[-1]}_{label}"] = nested(key, value)
    return config, {name: overrides or {} for name, overrides in variants.items()}


def run_suite(path: str, generate: bool = True, system: Optional[CTRAG] = None) -> list[Path]:
    config, variants = load_suite(path)
    system = system or CTRAG.from_config(config, generate=generate)
    questions = load_questions(config.paths.questions)
    root = Path(config.paths.output_dir) / Path(path).stem
    return [run(system.with_config(config.updated(overrides)), questions, str(root / name), generate)
            for name, overrides in variants.items()]


def evaluate(output_dir: str, questions: list[dict], judge: Optional[AnswerJudge] = None) -> dict:
    output = Path(output_dir)
    by_id = {question["question_id"]: question for question in questions}
    runs = []
    for run_file in sorted(output.glob("run_*.jsonl")):
        judgment_file = output / f"judgments_{run_file.stem}.jsonl"
        stored = {row["question_id"]: row["judgment"] for row in read_jsonl(str(judgment_file))}
        scores, judgments = {}, []
        for record in read_jsonl(str(run_file)):
            question_id = record["question_id"]
            row = score_retrieval(record, by_id[question_id])
            if record.get("answer") is not None and (judge is not None or question_id in stored):
                judgment = judge.judge(by_id[question_id], record) if judge is not None else stored[question_id]
                judgments.append({"question_id": question_id, "judgment": judgment})
                row.update(score_generation(judgment))
            scores[question_id] = row
        if judge is not None and judgments:
            write_jsonl(judgment_file, judgments)
        runs.append(summarize(scores, by_id))
    if not runs:
        raise ValueError(f"no run records in {output_dir}")
    metrics = {"runs": runs, "summary": mean_sd(runs)}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

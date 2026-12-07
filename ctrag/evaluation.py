from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from typing import Iterable, Optional

from .generation import fill_prompt
from .models import LLM

RETRIEVAL_METRICS = ("candidate_recall", "evidence_recall", "complete_support")
CITED_UNIT_METRICS = ("cited_unit_precision", "cited_unit_recall", "cited_unit_f1")
GENERATION_METRICS = (
    "answer_claim_precision",
    "answer_claim_recall",
    "answer_claim_f1",
    "fully_correct",
    "faithfulness",
    "citation_support",
)


def f1_score(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def recall_of(supporting: Iterable[str], retrieved: Iterable[str]) -> float:
    supporting, retrieved = set(supporting), set(retrieved)
    return len(supporting & retrieved) / len(supporting) if supporting else 0.0


def cited_unit_scores(cited: Iterable[str], supporting: Iterable[str], neutral: Iterable[str] = (),
                      invalid_citations: int = 0) -> dict:
    supporting = set(supporting)
    cited = set(cited) - set(neutral)
    correct = len(cited & supporting)
    total = len(cited) + invalid_citations
    precision = correct / total if total else 0.0
    recall = correct / len(supporting) if supporting else 0.0
    return {
        "cited_unit_precision": precision,
        "cited_unit_recall": recall,
        "cited_unit_f1": f1_score(precision, recall),
    }


def score_retrieval(record: dict, question: dict) -> dict:
    supporting = question["supporting_units"]
    delivered = [unit["unit_id"] for unit in record["evidence"]]
    scores = {
        "candidate_recall": recall_of(supporting, (c["unit_id"] for c in record["candidates"])),
        "evidence_recall": recall_of(supporting, delivered),
        "complete_support": float(set(supporting) <= set(delivered)),
    }
    if record.get("answer") is not None:
        scores.update(cited_unit_scores(record["cited_units"], supporting, question.get("neutral_units", ()),
                                        len(record.get("invalid_citations", ()))))
    return scores


class AnswerJudge:
    def __init__(self, llm: LLM, template: str):
        self.llm = llm
        self.template = template

    def judge(self, question: dict, record: dict) -> Optional[dict]:
        prompt = fill_prompt(self.template, question=question["question"],
                             reference_answer=question["reference_answer"],
                             answer=record["answer"] or "", evidence=record["evidence_text"])
        return parse_judgment(self.llm.generate(prompt))


def parse_judgment(output: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", output or "", re.DOTALL)
    if not match:
        return None
    try:
        judgment = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    required = ("answer_claims", "reference_claims", "citations")
    if not isinstance(judgment, dict) or any(not isinstance(judgment.get(key), list) for key in required):
        return None
    return judgment


def score_generation(judgment: Optional[dict]) -> dict:
    if judgment is None:
        return {**{name: None for name in GENERATION_METRICS}, "fully_correct": 0.0}
    answer_claims = judgment["answer_claims"]
    reference_claims = judgment["reference_claims"]
    citations = judgment["citations"]
    correct = sum(bool(c.get("correct")) for c in answer_claims)
    covered = sum(bool(c.get("covered")) for c in reference_claims)
    supported = sum(bool(c.get("supported")) for c in answer_claims)
    precision = correct / len(answer_claims) if answer_claims else 0.0
    recall = covered / len(reference_claims) if reference_claims else 0.0
    return {
        "answer_claim_precision": precision,
        "answer_claim_recall": recall,
        "answer_claim_f1": f1_score(precision, recall),
        "fully_correct": float(covered == len(reference_claims) and correct == len(answer_claims)),
        "faithfulness": supported / len(answer_claims) if answer_claims else None,
        "citation_support": (sum(bool(c.get("supports")) for c in citations) / len(citations)) if citations else None,
    }


def average(rows: list[dict]) -> dict:
    values = defaultdict(list)
    for row in rows:
        for name, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[name].append(value)
    summary = {name: 100.0 * sum(v) / len(v) for name, v in values.items()}
    summary["questions"] = len(rows)
    return summary


def summarize(scores: dict[str, dict], questions: dict[str, dict]) -> dict:
    groups = defaultdict(list)
    for question_id, row in scores.items():
        groups["all"].append(row)
        groups[questions[question_id].get("category", "uncategorized")].append(row)
    return {group: average(rows) for group, rows in groups.items()}


def mean_sd(runs: list[dict]) -> dict:
    result = {}
    for group in runs[0]:
        result[group] = {}
        for name in runs[0][group]:
            values = [run[group][name] for run in runs if name in run.get(group, {})]
            result[group][name] = {
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    return result

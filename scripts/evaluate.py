import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctrag.config import load_config
from ctrag.evaluation import AnswerJudge
from ctrag.experiment import evaluate, load_questions
from ctrag.generation import load_prompt
from ctrag.models import LLMClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", nargs="+")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    questions = load_questions(config.paths.questions)
    judge = None
    if args.judge:
        judge = AnswerJudge(LLMClient(config.models.judge), load_prompt(config.paths.judge_prompt))
    for output in args.outputs:
        folders = [output] if list(Path(output).glob("run_*.jsonl")) else sorted(
            str(p) for p in Path(output).iterdir() if p.is_dir())
        for folder in folders:
            summary = evaluate(folder, questions, judge)["summary"]
            print(folder)
            for group, metrics in summary.items():
                values = ", ".join(f"{name} {v['mean']:.1f} ± {v['sd']:.1f}"
                                   for name, v in metrics.items() if name != "questions")
                print(f"  {group}: {values}")


if __name__ == "__main__":
    main()

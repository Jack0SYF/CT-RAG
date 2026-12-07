import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctrag.config import load_config, nested
from ctrag.experiment import load_questions, run
from ctrag.pipeline import CTRAG


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--name", default="full")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        config = config.updated(nested(key, yaml.safe_load(value)))
    generate = not args.retrieval_only
    system = CTRAG.from_config(config, generate=generate)
    questions = load_questions(config.paths.questions)
    output = run(system, questions, str(Path(config.paths.output_dir) / args.name), generate)
    print(output)


if __name__ == "__main__":
    main()

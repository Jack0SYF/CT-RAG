import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctrag.experiment import run_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    for output in run_suite(args.suite, generate=not args.retrieval_only):
        print(output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path


X_AXIS = [
    ("WIKI", "TGN"),
    ("WIKI", "APAN"),
    ("WIKI", "JODIE"),
    ("REDDIT", "TGN"),
    ("REDDIT", "APAN"),
    ("REDDIT", "JODIE"),
    ("WIKI_TALK", "TGN"),
    ("WIKI_TALK", "APAN"),
    ("WIKI_TALK", "JODIE"),
    ("GDELT", "TGN"),
    ("GDELT", "APAN"),
    ("GDELT", "JODIE"),
]


def batch_size_for_dataset(dataset: str) -> int:
    # return 1200 if dataset in {"GDELT", "WIKI_TALK"} else 600
    return 2400


def parse_last_value(line: str) -> float:
    return float(line.strip().split(",")[-1])


def extract_metrics(log_path: Path) -> tuple[float, float]:
    lines = log_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{log_path} has fewer than 3 lines")
    ac = parse_last_value(lines[0])
    time_value = parse_last_value(lines[3])
    return time_value, ac


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract time/ac from janus epoch logs."
    )
    parser.add_argument(
        "--log-dir",
        default="logs/hades0-all",
        help="Directory containing janus log files.",
    )
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    print("dataset\tmodel\ttime\tac\tfile")
    for dataset, model in X_AXIS:
        batch_size = batch_size_for_dataset(dataset)
        filename = f"{dataset}-{model}-4-True-32-2-ft4-bs{batch_size}.log"
        log_path = log_dir / filename
        if not log_path.exists():
            print(f"{dataset}\t{model}\tMISSING\tMISSING\t{log_path}")
            continue

        time_value, ac = extract_metrics(log_path)
        print(f"{dataset}\t{model}\t{time_value}\t{ac}\t{log_path}")


if __name__ == "__main__":
    main()

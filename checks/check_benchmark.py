"""Fails if a GPU benchmark got slower than its baseline.

    python checks/check_benchmark.py mfs-shrink-123.out --benchmark mfs_shrink_bench

Reads what mfs_bench or mfs_shrink_bench printed, takes the middle of the rounds'
medians, and compares it with benchmark_baseline.json. Only results from the same type
of GPU can be compared. The same code has differed by about 7% between jobs, so smaller
slowdowns than the tolerance are not caught.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median_low

BASELINE = Path(__file__).with_name("benchmark_baseline.json")
LINE = re.compile(r"^(\S.*?)\s+runs=\d+\s+median=([\d.]+) ms", re.MULTILINE)


def read_medians(printed: str) -> dict[str, float]:
    """The middle round's median for each version, by name."""
    rounds: dict[str, list[float]] = {}
    for name, ms in LINE.findall(printed):
        rounds.setdefault(name, []).append(float(ms))
    return {name: median_low(times) for name, times in rounds.items()}


def compare(medians: dict[str, float], baseline: dict[str, float], tolerance: float) -> list[str]:
    """Print every version. Returns the ones that got slower or are missing."""
    failures = []
    for name, before in baseline.items():
        now = medians.get(name)
        if now is None:
            print(f"{name:<12} FAIL: not in the output")
            failures.append(name)
            continue
        change = now / before - 1
        slower = change > tolerance
        print(f"{name:<12}{now:8.3f} ms, was {before:.3f} ({change:+.0%})"
              f"  {'FAIL: slower' if slower else 'ok'}")  # fmt: skip
        if slower:
            failures.append(name)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare a benchmark with its baseline.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", choices=["mfs_bench", "mfs_shrink_bench"], required=True)
    parser.add_argument("--tolerance", type=float, default=0.15)
    args = parser.parse_args()
    baseline = json.loads(BASELINE.read_text())[args.benchmark]
    failures = compare(read_medians(args.output.read_text()), baseline["median_ms"], args.tolerance)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Decisions as text, for checking the C++ scheduler against the Python one.

    python runtime/decisions.py tests/data/decisions.txt

writes random situations and what the Python scheduler chooses in each. The C++ tests
must choose the same. include/mfs/trace.hpp describes the format.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))

from scheduler import (
    CameraState,
    Frame,
    Situation,
    choose_camera,
    choose_camera_with_urgency,
)


def choose(line: str) -> tuple[int | None, int]:
    """What the Python scheduler chooses in the situation on this line, and what it says."""
    values = [None if word == "-" else float(word) for word in line.split()]
    now_ms, usual_ms, reserve_ms, chosen = values[:4]
    cameras = []
    for i in range(4, len(values), 7):
        newest_ms, last_ms, limit_ms, signal_limit_ms, ahead, signal, motion = values[i : i + 7]
        cameras.append(
            CameraState(
                limit_ms=limit_ms,
                last_result_ms=last_ms,
                newest=None if newest_ms is None else Frame(len(cameras), newest_ms),
                situation=Situation(bool(ahead), bool(signal), motion),
                signal_limit_ms=signal_limit_ms,
            )
        )
    if usual_ms is None:
        return choose_camera(cameras, now_ms), int(chosen)
    return choose_camera_with_urgency(cameras, now_ms, usual_ms, reserve_ms), int(chosen)


def random_line(rng: random.Random) -> str | None:
    """One random situation with the Python scheduler's choice, or None if it has none.

    Many times are multiples of 10, so that ties are common.
    """

    def ms(low: float, high: float) -> float:
        return rng.choice([rng.uniform(low, high), rng.randrange(int(low), int(high) + 1, 10)])

    now_ms = ms(200, 400)
    plan = rng.choice(["- -", f"{ms(10, 30)!r} {ms(0, 30)!r}"])
    cameras = []
    for _ in range(rng.randint(1, 8)):
        newest = "-" if rng.random() < 0.3 else repr(ms(100, 200))
        signal_limit = "-" if rng.random() < 0.5 else repr(ms(50, 250))
        motion = rng.choice([0, 0, 0.5, rng.random()])
        cameras.append(
            f"{newest} {ms(0, 200)!r} {ms(100, 300)!r} {signal_limit}"
            f" {rng.randint(0, 1)} {rng.randint(0, 1)} {motion!r}"
        )
    situation = " ".join(cameras)
    chosen, _ = choose(f"{now_ms!r} {plan} 0 {situation}")
    return None if chosen is None else f"{now_ms!r} {plan} {chosen} {situation}"


def random_trace(count: int = 1500) -> str:
    rng = random.Random(1)
    lines = []
    while len(lines) < count:
        line = random_line(rng)
        if line is not None:
            lines.append(line)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(random_trace())

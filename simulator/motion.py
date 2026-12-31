"""Turns motion into urgency. src/runtime/motion.cpp has the same rule."""

from __future__ import annotations

STILL_BELOW = 0.5  # a camera is still if less than this share of its picture moved


def motion_urgency(moved_shares: list[float]) -> list[float]:
    """How urgent motion makes each camera, given how much of its picture moved.

    While the car drives, everything seems to move, so motion says nothing about what
    matters. So it only counts while more than half of the cameras are still.
    """
    still = sum(share < STILL_BELOW for share in moved_shares)
    if 2 * still > len(moved_shares):
        return list(moved_shares)
    return [0.0] * len(moved_shares)

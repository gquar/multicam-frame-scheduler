"""Draws the README's figures as SVG files, for light and dark pages.

    python docs/figures.py

The timeline comes from the simulator. The other two show numbers measured on a GPU,
copied from the files in results/ that are named next to them.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "simulator"), str(ROOT / "runtime")]

from live import make_drive, simulated

WIDTH = 860
DETECT_MS = 9.4  # the median in results/2026-12-30-motion-as-urgency.md


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    quiet_text: str
    line: str
    quiet_mark: str
    accent: str
    series: tuple[str, ...]
    ramp: tuple[str, ...]  # from few to many


LIGHT = Theme(
    "light", "#ffffff", "#191919", "#666666", "#e4e4e4", "#b5b5b5", "#257de0",
    ("#257de0", "#f47230", "#00b894", "#f2a600"),
    ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"),
)  # fmt: skip
DARK = Theme(
    "dark", "#0d1117", "#efefef", "#9c9c9c", "#2b3138", "#5d646d", "#338ced",
    ("#338ced", "#e76624", "#00a888", "#d28e05"),
    ("#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"),
)  # fmt: skip


class Drawing:
    def __init__(self, theme: Theme, height: int, description: str) -> None:
        self.theme = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" role="img" '
            'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
            f"<title>{description}</title>",
            f'<rect width="{WIDTH}" height="{height}" fill="{theme.surface}"/>',
        ]

    def text(self, x, y, words, size=13, color=None, weight=400, anchor="start") -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color or self.theme.text}">{words}</text>'
        )

    def rect(self, x, y, width, height, color, radius=0) -> None:
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" '
            f'rx="{radius}" fill="{color}"/>'
        )

    def line(self, x1, y1, x2, y2) -> None:
        self.parts.append(
            f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{self.theme.line}"/>'
        )

    def save(self, name: str) -> None:
        path = ROOT / "docs" / "figures" / f"{name}-{self.theme.name}.svg"
        path.write_text("\n".join([*self.parts, "</svg>"]) + "\n")


CAMERAS = ("Front", "Front left", "Front right", "Side left", "Side right", "Rear left",
           "Rear right")  # fmt: skip


def draw_timeline(theme: Theme) -> None:
    """One second of each policy in the simulator, with made-up cameras."""
    drive = make_drive(16)
    order = [
        drive.cameras.index("ring_" + name.lower().replace(" ", "_"))
        for name in ("Front center", *CAMERAS[1:])
    ]
    detect_ms = [DETECT_MS] * sum(map(len, drive.frames_ms))
    start_ms, left, per_ms, row = 8000, 96, 0.64, 18

    drawing = Drawing(
        theme, 430, "Which camera the GPU works on during one second, for two scheduling policies"
    )
    for panel, (name, urgency) in enumerate((("Newest first", False), ("Urgent first", True))):
        report = simulated(drive, detect_ms, 150.0, urgency)
        top = 52 + panel * 190
        says = "spare time goes to the front camera" if urgency else "the cameras take turns"
        drawing.text(left, top - 24, name, 15, weight=600)
        drawing.text(left + 104, top - 24, says, 13, theme.quiet_text)
        drawing.text(WIDTH - 12, top - 24, "Results per second", 12, theme.quiet_text, anchor="end")
        for index, camera in enumerate(order):
            y = top + index * row
            front = index == 0
            drawing.text(left - 12, y + 12, CAMERAS[index], 12, anchor="end",
                         color=theme.text if front else theme.quiet_text,
                         weight=600 if front else 400)  # fmt: skip
            drawing.line(left, y + row - 1, left + 1000 * per_ms, y + row - 1)
            for result in report.results:
                begin = max(result.started_ms - start_ms, 0)
                end = min(result.finished_ms - start_ms, 1000)
                if result.frame.camera == camera and end - begin > 5:  # not just a sliver
                    drawing.rect(left + begin * per_ms, y + 2, (end - begin) * per_ms - 2, 13,
                                 theme.accent if front else theme.quiet_mark, 2)  # fmt: skip
            rate = report.results_per_second(camera, 0, report.duration_ms)
            drawing.text(WIDTH - 12, y + 12, f"{rate:.1f}", 12, anchor="end",
                         color=theme.text if front else theme.quiet_text,
                         weight=600 if front else 400)  # fmt: skip
    for ms in range(0, 1001, 250):
        drawing.text(left + ms * per_ms, 52 + 190 + 7 * row + 18, f"{ms} ms", 12,
                     theme.quiet_text, anchor="middle")  # fmt: skip
    drawing.text(left, 416, "Each block is one picture being searched for objects. "
                 f"Simulated, with the {DETECT_MS} ms per picture measured on a GPU.", 12, theme.quiet_text)  # fmt: skip
    drawing.save("timeline")


# results/2026-12-30-motion-as-urgency.md: lowest and highest of three runs
RATES = {
    "Newest first": ((13.4, 13.8), (13.4, 14.1), (13.4, 13.8), (13.4, 13.8), (13.4, 13.8),
                     (13.4, 14.1), (13.4, 13.8)),
    "Urgent first": ((19.7, 20.1), (12.3, 12.7), (12.3, 12.7), (12.3, 12.7), (12.3, 12.7),
                     (12.3, 12.3), (12.3, 12.7)),
    "Urgent first, with motion": ((20.0, 20.1), (18.0, 18.6), (8.8, 9.5), (11.2, 11.6),
                                  (9.5, 9.9), (10.6, 10.9), (14.4, 15.9)),
}  # fmt: skip
DIRECTIONS = (0, -45, 45, -99, 99, -153, 153)  # degrees from straight ahead, roughly


def draw_cameras(theme: Theme) -> None:
    """The car from above, with how often each camera got a result."""
    drawing = Drawing(theme, 392, "Results per second of each camera around the car")
    lowest, highest, outer, inner = 8, 20, 118, 40

    def color(rate: float) -> tuple[str, str]:
        step = (rate - lowest) / (highest - lowest) * len(theme.ramp)
        step = min(max(int(step), 0), len(theme.ramp) - 1)
        dark_fill = step >= 3 if theme.name == "light" else step <= 2
        return theme.ramp[step], "#ffffff" if dark_fill else "#191919"

    for panel, (name, rates) in enumerate(RATES.items()):
        cx, cy = 146 + panel * 284, 186
        drawing.text(cx, 30, name, 15, weight=600, anchor="middle")
        for direction, (low, high) in zip(DIRECTIONS, rates):
            rate = (low + high) / 2
            fill, ink = color(rate)
            a, b = (math.radians(direction + turn) for turn in (-21, 21))
            points = [(radius * math.sin(angle), -radius * math.cos(angle))
                      for radius, angle in ((inner, a), (outer, a), (outer, b), (inner, b))]  # fmt: skip
            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = (
                (cx + x, cy + y) for x, y in points
            )
            drawing.parts.append(
                f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}A{outer} {outer} 0 0 1 {x3:.1f} '
                f'{y3:.1f}L{x4:.1f} {y4:.1f}A{inner} {inner} 0 0 0 {x1:.1f} {y1:.1f}Z" '
                f'fill="{fill}"/>'
            )
            middle = math.radians(direction)
            drawing.text(cx + 86 * math.sin(middle), cy - 86 * math.cos(middle) + 5,
                         f"{rate:.1f}", 14, ink, 600, "middle")  # fmt: skip
        drawing.rect(cx - 13, cy - 27, 26, 54, theme.quiet_mark, 7)
        drawing.rect(cx - 9, cy - 15, 18, 9, theme.surface, 2)  # the windshield
    drawing.text(WIDTH / 2, 338, "Results per second while the car stood still. Front is up, "
                 "and directions are approximate.", 12, theme.quiet_text, anchor="middle")  # fmt: skip
    drawing.text(WIDTH / 2, 356, "Measured on a slice of an NVIDIA A100. Each number is the "
                 "middle of the range of three runs.", 12, theme.quiet_text, anchor="middle")  # fmt: skip
    drawing.text(WIDTH / 2, 374, "With motion, the front left camera gets more because "
                 "it had moving objects in view.", 12, theme.quiet_text, anchor="middle")  # fmt: skip
    drawing.save("cameras")


STEPS = ("Comparing pixels", "Copying to and from the GPU", "Reserving and freeing memory",
         "Work on the CPU")  # fmt: skip
# Whole call, then the steps. results/2026-12-28-four-pixels-at-a-time.md, round 3, and
# results/2026-12-28-reusing-gpu-memory.md, round 1
MOTION_MS = {
    "First version": (1.43, (1.030, 0.203, 0.141, 0.057)),
    "Four pixels per instruction": (0.65, (0.255, 0.203, 0.141, 0.057)),
    "And reusing GPU memory": (0.38, (0.257, 0.103, 0.0, 0.027)),
}


def draw_motion(theme: Theme) -> None:
    """Where the time of one motion estimation goes."""
    drawing = Drawing(theme, 222, "Time to estimate motion in one frame, for three versions")
    left, per_ms = 206, 400
    x = 48
    for color, step in zip(theme.series, STEPS):
        drawing.rect(x, 17, 11, 11, color, 2)
        drawing.text(x + 16, 27, step, 12, theme.quiet_text)
        x += 44 + len(step) * 6.4
    for index, (name, (total, steps)) in enumerate(MOTION_MS.items()):
        y = 52 + index * 42
        drawing.text(left - 12, y + 16, name, 13, anchor="end")
        x = left
        for color, ms in zip(theme.series, steps):
            if ms:
                drawing.rect(x, y, ms * per_ms - 2, 22, color, 2)
            x += ms * per_ms
        drawing.text(x + 8, y + 16, f"{total:.2f} ms", 14, weight=600)
    drawing.text(left, 192, "One 1280x720 frame on a slice of an NVIDIA A100. Each step was "
                 "timed on its own, so the steps", 12, theme.quiet_text)  # fmt: skip
    drawing.text(left, 208, "add up to slightly more than the whole call, which is the number "
                 "at the end.", 12, theme.quiet_text)  # fmt: skip
    drawing.save("motion-time")


if __name__ == "__main__":
    for theme in (LIGHT, DARK):
        draw_timeline(theme)
        draw_cameras(theme)
        draw_motion(theme)

"""Draw the README figures: charts from the reports, once for each GitHub theme, and examples.

The example retinas are drawn by code. No real photo is used.
Run from the repository root: python scripts/draw_figures.py
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fundusq.grades import REJECT_FLOOR

# From fundusq.replay and fundusq.retrain, which are slow to load. A test compares them.
ACCEPTED, MIN_GAIN_NEW = 0.05, 0.05

REPORTS = Path("reports")
FIGURES = Path("docs/figures")

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "soft": "#666666",
        "grid": "#e4e4e4",
        "after": "#257de0",
        "before": "#f47230",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "soft": "#9c9c9c",
        "grid": "#383838",
        "after": "#338ced",
        "before": "#e76624",
    },
}
WIDTH = 760
LEFT, RIGHT = 210, 590  # the plot, between the names and the values
NAMES = {"before": "Before (version 2)", "after": "After (version 3)"}
NEW, OLD = "new_locked_test", "old_locked_test"
GROUPS = [
    (NEW, "macro_f1", "New group: macro F1", 92),
    (NEW, "reject_sensitivity", "New group: Reject sensitivity", 184),
    (OLD, "macro_f1", "Old groups: macro F1", 296),
    (OLD, "reject_sensitivity", "Old groups: Reject sensitivity", 388),
]


MEASURES = {"psi": "PSI", "ks": "KS"}
SPEED = {
    "all_photos_from_the_new_group": "every photo is new",
    "a_quarter_from_the_new_group": "a quarter are new",
}
Theme = dict[str, str]
Scale = tuple[float, float]
Pixels = NDArray[np.floating[Any]]


def across(value: float, low: float, high: float) -> float:
    return round(LEFT + (value - low) / (high - low) * (RIGHT - LEFT), 1)


def text(x: float, y: float, words: str, colour: str, more: str = "") -> str:
    return f'<text x="{x}" y="{y}" font-size="13" fill="{colour}"{more}>{words}</text>'


def bold(x: float, y: float, words: str, theme: Theme) -> str:
    return text(x, y, words, theme["ink"], ' font-weight="600"')


def heading(title: str, about: str, theme: Theme) -> list[str]:
    return [
        f'<text x="24" y="34" font-size="16" font-weight="600" fill="{theme["ink"]}">'
        f"{title}</text>",
        text(24, 55, about, theme["soft"]),
    ]


def tick(x: float, top: int, bottom: int, label: str, theme: Theme) -> str:
    return (
        f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{theme["grid"]}"/>'
        f'<text x="{x}" y="{bottom + 20}" font-size="12" text-anchor="middle" '
        f'fill="{theme["soft"]}">{label}</text>'
    )


def rule(x: float, top: int, bottom: int, label: str, theme: Theme) -> str:
    """A dashed line for a limit that was written down before the results."""
    return (
        f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{theme["soft"]}" '
        f'stroke-width="1.5" stroke-dasharray="6 4"/>'
        f'<text x="{x}" y="{bottom + 14}" font-size="12" text-anchor="middle" '
        f'fill="{theme["soft"]}" stroke="{theme["surface"]}" stroke-width="5" '
        f'paint-order="stroke">{label}</text>'
    )


def dot(found: Sequence[float], scale: Scale, y: int, colour: str, theme: Theme) -> str:
    """The value as a dot, on a line from its low to its high end."""
    x, low, high = (across(one, *scale) for one in found)
    return (
        f'<line x1="{low}" y1="{y}" x2="{high}" y2="{y}" '
        f'stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
        f'<circle cx="{x}" cy="{y}" r="6" fill="{colour}" '
        f'stroke="{theme["surface"]}" stroke-width="2"/>'
    )


def value(y: int, main: str, rest: str, theme: Theme) -> str:
    words = f'{main} <tspan fill="{theme["soft"]}">({rest})</tspan>'
    return text(RIGHT + 24, y + 4, words, theme["ink"])


def picture(height: int, title: str, parts: list[str], theme: Theme) -> str:
    back = f'<rect width="{WIDTH}" height="{height}" rx="8" fill="{theme["surface"]}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" role="img" '
        "font-family=\"system-ui, -apple-system, 'Segoe UI', sans-serif\">\n"
        f"<title>{title}</title>\n" + "\n".join([back, *parts]) + "\n</svg>\n"
    )


def locked_test(theme: Theme) -> str:
    results = report("phase7_locked_test")
    scale = 0.75, 0.95
    parts = heading(
        "Retraining helped on the new group, but found fewer Reject photos there",
        f"Locked test: {results['photos'][NEW]:,} photos of the new group and "
        f"{results['photos'][OLD]:,} of the old ones. Dot: score. Line: 95% interval.",
        theme,
    )
    for step in range(5):
        at = scale[0] + step * 0.05
        parts.append(tick(across(at, *scale), 76, 470, f"{at:.2f}", theme))
    floor = across(REJECT_FLOOR, *scale)
    for top in (top for _, measure, _, top in GROUPS if measure == "reject_sensitivity"):
        parts.append(rule(floor, top - 8, top + 66, f"Safety floor {REJECT_FLOOR}", theme))
    for group, measure, title, top in GROUPS:
        parts.append(bold(24, top + 5, title, theme))
        for row, (model, name) in enumerate(NAMES.items()):
            y = top + 24 + row * 28
            found = results[model]["scores"][group][measure]
            low, high = found["interval"]
            parts += [
                text(24, y + 4, name, theme["ink"]),
                dot((found["value"], low, high), scale, y, theme[model], theme),
                value(y, f"{found['value']:.3f}", f"{low:.3f} to {high:.3f}", theme),
            ]
    return picture(510, "Macro F1 and Reject sensitivity before and after retraining", parts, theme)


def drift_alert(theme: Theme) -> str:
    results = report("phase5_drift")
    parts = heading(
        "The alert is fast, but it raises more false alarms than I allowed",
        "Replay of held-out photos. Each check compares the last 200 photos with normal ones.",
        theme,
    )
    colour = theme["after"]
    parts.append(bold(24, 92, "False alarms in normal traffic. Line: 95% interval.", theme))
    shares = 0.0, 0.3
    parts += [tick(across(n / 100, *shares), 106, 182, f"{n}%", theme) for n in (0, 10, 20, 30)]
    parts.append(rule(across(ACCEPTED, *shares), 106, 188, f"Rule {ACCEPTED:.0%}", theme))
    for row, (name, label) in enumerate(MEASURES.items()):
        y = 128 + row * 30
        found = results["normal_windows"][name]
        rate, (low, high) = found["false_alarm_rate"], found["interval"]
        parts += [
            text(24, y + 4, label, theme["ink"]),
            dot((rate, low, high), shares, y, colour, theme),
            value(y, f"{rate:.1%}", f"{low:.1%} to {high:.1%}", theme),
        ]
    parts.append(
        bold(
            24,
            246,
            "New photos until the first alert. Dot: half of the runs have one. Line: 95% do.",
            theme,
        )
    )
    photos = 0, 500
    parts += [tick(across(n, *photos), 260, 396, str(n), theme) for n in range(0, 501, 100)]
    rows = [(change, name) for change in SPEED for name in MEASURES]
    for row, (change, name) in enumerate(rows):
        y = 282 + row * 30
        found = results["after_the_change"][change][name]
        half, most = found["median_photos"], found["p95_photos"]
        parts += [
            text(24, y + 4, f"{MEASURES[name]}, {SPEED[change]}", theme["ink"]),
            dot((half, half, most), photos, y, colour, theme),
            value(y, str(half), f"95% within {most}", theme),
        ]
    return picture(434, "False alarms and speed of the drift alert", parts, theme)


def label_budgets(theme: Theme) -> str:
    results = report("phase6_results")
    scale = -0.05, 0.11
    parts = heading(
        "Only one of five label budgets passed the promotion rules",
        f"Change in macro F1 against the live model, on {results['photos']['new_gate']} photos "
        "of the new group. Line: 95% interval.",
        theme,
    )
    for at, label in ((-0.05, "-0.05"), (0, "no change"), (0.1, "+0.10")):
        parts.append(tick(across(at, *scale), 76, 246, label, theme))
    needed = across(MIN_GAIN_NEW, *scale)
    parts.append(rule(needed, 76, 252, f"needed {MIN_GAIN_NEW:+.2f}", theme))
    for row, one in enumerate(results["candidates"]):
        y = 98 + row * 32
        found = one["change"]["new_gate"]["macro_f1"]
        low, high = found["interval"]
        chosen = one["labels"] == results["promoted_labels"]
        name = f"{one['labels']:,} new labels"
        parts += [
            bold(24, y + 4, f"{name}, promoted", theme)
            if chosen
            else text(24, y + 4, name, theme["ink"]),
            dot(
                (found["value"], low, high),
                scale,
                y,
                theme["after" if chosen else "soft"],
                theme,
            ),
            value(y, f"{found['value']:+.3f}", f"{low:.3f} to {high:.3f}", theme),
        ]
    return picture(284, "Gain on the new group for five label budgets", parts, theme)


def vessels(size: int) -> Pixels:
    """How much vessel covers each pixel, 0 to 1: four main ones, each with branches."""
    rng = np.random.default_rng(3)
    cover = np.zeros((size, size), np.uint8)
    # Each grows from the optic disc: x, y, direction, bend for each step, width.
    growing = [
        (0.70, 0.47, -2.15, -0.021, 0.0110),
        (0.70, 0.51, 2.15, 0.021, 0.0110),
        (0.70, 0.47, -1.05, 0.016, 0.0080),
        (0.70, 0.51, 1.05, -0.016, 0.0080),
        (0.69, 0.47, -2.45, -0.014, 0.0060),
        (0.69, 0.51, 2.45, 0.014, 0.0060),
    ]
    while growing:
        x, y, angle, bend, width = growing.pop()
        for step in range(1, 90):
            start = int(x * size), int(y * size)
            angle += bend + rng.normal(0, 0.035)
            x, y = x + 0.011 * np.cos(angle), y + 0.011 * np.sin(angle)
            thick = max(1, round(width * size))
            cv2.line(cover, start, (int(x * size), int(y * size)), 255, thick, cv2.LINE_AA)
            width *= 0.987
            if step % 17 == 0 and width > 0.0028:
                side = 1 if step % 34 == 0 else -1
                growing.append((x, y, angle + side * 0.75, side * -0.008, width * 0.62))
            if width < 0.0016 or np.hypot(x - 0.40, y - 0.51) < 0.10:  # not over the macula
                break
    return cover.astype(np.float32)[:, :, None] / 255


def drawn_retina() -> Pixels:
    size = 1440
    down, right = np.mgrid[0:size, 0:size].astype(np.float32) / size

    def spot(x: float, y: float, wide: float) -> Pixels:
        shape: Pixels = np.exp(-((right - x) ** 2 + (down - y) ** 2) / (2 * wide**2))
        return shape[:, :, None]

    image = np.array([38, 84, 196], np.float32) * (0.62 + 0.45 * spot(0.5, 0.48, 0.30))
    image *= 1 - 0.42 * spot(0.40, 0.51, 0.050)  # the macula
    image += np.array([70, 110, 60], np.float32) * spot(0.70, 0.49, 0.045)
    disc = np.clip((0.054 - np.hypot(right - 0.70, (down - 0.49) * 0.9)) / 0.012, 0, 1)
    image += (np.array([135, 205, 246], np.float32) - image) * disc[:, :, None] * 0.92
    image += (np.array([22, 28, 112], np.float32) - image) * vessels(size) * 0.80
    edge = np.clip((0.468 - np.hypot(right - 0.5, down - 0.5)) / 0.006, 0, 1)
    small = cv2.resize(image * edge[:, :, None], (480, 480), interpolation=cv2.INTER_AREA)
    return np.asarray(np.clip(small, 0, 255), np.float32)


def examples() -> dict[str, bytes]:
    """The same drawn retina three times: clear, out of focus and too dark."""
    clear = drawn_retina()
    images = {"clear": clear, "blurred": cv2.GaussianBlur(clear, (0, 0), 8), "dark": clear * 0.28}
    return {
        f"drawn_{name}.jpg": cv2.imencode(".jpg", image.astype(np.uint8))[1].tobytes()
        for name, image in images.items()
    }


def report(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
    return found


def charts() -> dict[str, str]:
    return {
        f"{chart.__name__}_{name}.svg": chart(theme)
        for chart in (locked_test, drift_alert, label_budgets)
        for name, theme in THEMES.items()
    }


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, chart in charts().items():
        (FIGURES / name).write_text(chart, encoding="utf-8", newline="\n")
    for name, data in examples().items():
        (FIGURES / name).write_bytes(data)


if __name__ == "__main__":
    main()

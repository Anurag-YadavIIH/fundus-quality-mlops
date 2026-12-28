"""Draw the README figure from reports/phase7_locked_test.json, once for each GitHub theme.

Run from the repository root: python scripts/draw_results_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

from fundusq.grades import REJECT_FLOOR

RESULTS = Path("reports/phase7_locked_test.json")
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
WIDTH, HEIGHT = 760, 510
LEFT, RIGHT = 210, 590  # the plot, between the names and the values
LOW, HIGH = 0.75, 0.95
NAMES = {"before": "Before (version 2)", "after": "After (version 3)"}
NEW, OLD = "new_locked_test", "old_locked_test"
GROUPS = [
    (NEW, "macro_f1", "New group: macro F1", 92),
    (NEW, "reject_sensitivity", "New group: Reject sensitivity", 184),
    (OLD, "macro_f1", "Old groups: macro F1", 296),
    (OLD, "reject_sensitivity", "Old groups: Reject sensitivity", 388),
]


def across(value: float) -> float:
    return round(LEFT + (value - LOW) / (HIGH - LOW) * (RIGHT - LEFT), 1)


def draw(results: dict, theme: dict[str, str]) -> str:
    ink, soft = theme["ink"], theme["soft"]
    parts = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{theme["surface"]}"/>',
        f'<text x="24" y="34" font-size="16" font-weight="600" fill="{ink}">'
        "Retraining helped on the new group, but found fewer Reject photos there</text>",
        f'<text x="24" y="55" font-size="13" fill="{soft}">'
        f"Locked test: {results['photos'][NEW]:,} photos of the new group and "
        f"{results['photos'][OLD]:,} of the old ones. Dot: score. Line: 95% interval.</text>",
    ]
    for step in range(5):
        value = LOW + step * 0.05
        x = across(value)
        parts.append(
            f'<line x1="{x}" y1="76" x2="{x}" y2="470" stroke="{theme["grid"]}"/>'
            f'<text x="{x}" y="490" font-size="12" text-anchor="middle" fill="{soft}">'
            f"{value:.2f}</text>"
        )
    floor = across(REJECT_FLOOR)
    for top in (top for _, measure, _, top in GROUPS if measure == "reject_sensitivity"):
        parts.append(
            f'<line x1="{floor}" y1="{top - 8}" x2="{floor}" y2="{top + 66}" stroke="{soft}" '
            f'stroke-width="1.5" stroke-dasharray="6 4"/>'
            f'<text x="{floor}" y="{top + 80}" font-size="12" text-anchor="middle" fill="{soft}" '
            f'stroke="{theme["surface"]}" stroke-width="5" paint-order="stroke">'
            f"Safety floor {REJECT_FLOOR}</text>"
        )
    for group, measure, title, top in GROUPS:
        parts.append(
            f'<text x="24" y="{top + 5}" font-size="13" font-weight="600" fill="{ink}">'
            f"{title}</text>"
        )
        for row, (model, name) in enumerate(NAMES.items()):
            y = top + 24 + row * 28
            found = results[model]["scores"][group][measure]
            low, high = found["interval"]
            colour = theme[model]
            parts.append(
                f'<text x="24" y="{y + 4}" font-size="13" fill="{ink}">{name}</text>'
                f'<line x1="{across(low)}" y1="{y}" x2="{across(high)}" y2="{y}" '
                f'stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
                f'<circle cx="{across(found["value"])}" cy="{y}" r="6" fill="{colour}" '
                f'stroke="{theme["surface"]}" stroke-width="2"/>'
                f'<text x="{RIGHT + 24}" y="{y + 4}" font-size="13" fill="{ink}">'
                f'{found["value"]:.3f} <tspan fill="{soft}">({low:.3f} to {high:.3f})</tspan>'
                "</text>"
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        "font-family=\"system-ui, -apple-system, 'Segoe UI', sans-serif\">\n"
        "<title>Macro F1 and Reject sensitivity before and after retraining</title>\n"
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def main() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        path = FIGURES / f"locked_test_{name}.svg"
        path.write_text(draw(results, theme), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

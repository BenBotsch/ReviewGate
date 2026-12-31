"""Draw the figure of the README from ``results/test.json``.

Run ``uv run --group figures python scripts/figures.py`` after a new evaluation.
"""

import json
from pathlib import Path

import figkit
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "R1": "R1 No vague words",
    "R2": "R2 Use shall",
    "R3": "R3 One obligation",
    "R4": "R4 Measurable",
    "R5": "R5 Condition stated",
    "R6": "R6 No contradiction",
}
BAR = 0.38


def draw_rules(theme: figkit.Theme) -> Figure:
    """Share of the labelled violations that each kind of check finds, per rule."""
    text = (ROOT / "results" / "test.json").read_text(encoding="utf-8")
    results = json.loads(text)["results"]
    figure, ax = plt.subplots(figsize=(6.4, 3.4))
    for offset, key, name, colour in (
        (-BAR / 2, "code", "code rules only", theme.series[1]),
        (BAR / 2, "agent", "code rules and agent", theme.series[0]),
    ):
        shares, labels = [], []
        for rule in RULES:
            expected = [r for r in results if rule in r["expected"]]
            found = sum(rule in r[key] for r in expected)
            shares.append(found / len(expected))
            labels.append(f"{found} of {len(expected)}")
        positions = [index + offset for index in range(len(RULES))]
        bars = ax.barh(positions, shares, height=BAR, color=colour, label=name)
        figkit.bar_labels(ax, bars, theme, labels=labels)
    ax.set_yticks(range(len(RULES)), list(RULES.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    figkit.category_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.0), ncols=2)
    figkit.title(
        ax,
        "The model adds the rules that code cannot check",
        theme,
        subtitle="Violations found on 26 test requirements, qwen3:8b, one run",
    )
    return figure


if __name__ == "__main__":
    figkit.render(ROOT / "docs" / "figures", "rules", draw_rules, outputs=(figkit.SVG,))

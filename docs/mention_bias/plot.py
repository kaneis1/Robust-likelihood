"""Regenerate the report figure from tokens.csv using matplotlib."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "tokens.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sentences = list(dict.fromkeys(row["sentence"] for row in rows))
    groups = [[row for row in rows if row["sentence"] == s] for s in sentences[:3]]
    ink, muted, rule = "#162E47", "#465F74", "#D6E0E8"
    colors = ["#2365A6", "#A54A0B", "#6351A0"]
    fig = plt.figure(figsize=(10, 7.2), facecolor="white")
    fig.text(.065, .938, "The cuisine name drives the likelihood ratio", weight="bold", color=ink, size=18)
    fig.text(.065, .894, "Cumulative log likelihood ratio in nats. Positive favors Thai. Negative favors Italian.",
             color=muted, size=11)
    ax = fig.add_axes([.105, .49, .82, .37])
    ax.set(xlim=(-.12, 4.72), ylim=(-7.3, 9.3), yticks=[-6, -3, 0, 3, 6, 9])
    ax.set_xticks(range(4), ["Through ‘want’", "Cuisine name", "‘food’", "Period"])
    ax.hlines([-6, -3, 3, 6, 9], -.12, 3.03, color=rule, lw=.7, zorder=1)
    ax.axhline(0, color=muted, lw=1)
    ax.axvspan(.81, 1.19, color="#EDF2F7", zorder=0)
    for group, color, marker in zip(groups, colors, ["o", "s", "^"]):
        values = [float(row["cumulative"]) for row in group[-4:]]
        ax.plot(range(4), values, color=color, marker=marker, lw=2.5, ms=7, zorder=3)
        ax.text(3.11, values[-1], f"{values[-1]:+.2f}   {group[0]['sentence']}", color=color,
                weight="bold", va="center", size=10.3)
    ax.text(1.08, 2.99 - .66, "+2.99", color=colors[1], va="top", size=10.5)
    ax.tick_params(colors=muted, length=0, pad=7, labelsize=10)
    ax.spines[:].set_visible(False)

    fig.text(.065, .365, "Each token’s contribution in “I don’t want Thai food.”", color=ink,
             weight="bold", size=14)
    detail = fig.add_axes([.19, .055, .73, .27])
    negative = groups[1]
    values = [float(row["d_t"]) for row in negative]
    detail.axvline(0, color=muted, lw=1)
    detail.barh(range(len(values)), values, color=[colors[1] if i == 4 else "#829AAC" for i in range(7)],
                height=.62)
    for i, value in enumerate(values):
        detail.text(value + (.055 if value >= 0 else -.055), i, f"{value:+.3f}", va="center",
                    ha="left" if value >= 0 else "right", size=10.5, color=colors[1] if i == 4 else ink)
    detail.set_yticks(range(len(values)), [r["token"].strip() for r in negative])
    detail.set(xlim=(-1.1, 3.5), ylim=(6.6, -.6), xticks=[])
    detail.tick_params(length=0, colors=ink, labelsize=11, pad=8)
    detail.spines[:].set_visible(False)
    fig.savefig(folder / "mention_bias.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).parent)

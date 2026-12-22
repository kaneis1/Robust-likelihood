"""Week of 15 Dec (docs/week_dec15_plan.md, section 6): summary.md, five figures and the prediction scorecard.

Reads the results folder: metrics_a1 (bin widths), metrics_a2 (outliers), metrics_b (references and
negations), metrics_c1 (augmentation data), metrics_c3 (student-eval --negation) and metrics_c (dec-grid),
metrics_d1 (CLIPS pools), metrics_d2 (the Part D runs on restaurant) and metrics_d3 (the students inside CLIPS); and docs/clips_results' Phase 3 and 4
metrics for Qwen3-8B-Base and Qwen3-0.6B-Base. A part whose metrics are missing is reported as not run.
Part D's predictions (P-D1..P-D5) are computed here, because they join the restaurant grid with CLIPS.

Two hand-written files are included verbatim when present: headline.md (the five opening lines, one per
question) and discussion.md (notes for Xuan, and every deviation from the plan).

Figures follow wk_report: the reference palette's categorical slots in a fixed order, a marker per series as
a second channel, a legend, and recessive grid and axes. Each is written as .png, .pdf and .csv.
"""

from __future__ import annotations

import re
from pathlib import Path

from robust_likelihood.multiwoz.report import DASHED, INK, _pyplot, write_csv
from robust_likelihood.multiwoz.sim_report import _get, _save, num, pct, table
from robust_likelihood.storage import read_json

SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")  # wk_report's order
MARKS = ("o", "s", "^", "D", "v", "P")
OUT = Path("docs") / "week_dec15_results"
CLIPS_OUT = Path("docs") / "clips_results"
WIDTHS = ("0.1", "0.25", "0.5", "1.0", "2.0", "3.0")
REFS = ("none", "broad", "chat", "help")
CELLS = ("none|off", "broad|off", "chat|off", "none|on", "broad|on", "chat|on")
CLIPS_DOMAINS = ("mdkg", "vh")
DOMAIN_NAMES = {"mdkg": "mDKG", "vh": "VH", "restaurant": "restaurant"}
CLIPS_KINDS = ("para1", "para2", "typo1", "fill1")
BASELINES = (("qwen3_8b", "Qwen3-8B-Base"), ("qwen3_0p6b", "Qwen3-0.6B-Base"))
NEG_SCORERS = (
    ("raw qwen3_base|F", "Qwen3-8B-Base (= teacher, continuous)"),
    ("raw qwen3_06_base|F", "Qwen3-0.6B-Base"),
    ("raw osim_mid|S", "OSim-8B-Mid"),
    ("teacher none w1", "teacher, none, 6 bins"),
    ("teacher broad w1", "teacher, broad, 6 bins"),
    ("teacher chat w1", "teacher, chat, 6 bins"),
    ("teacher help w1", "teacher, help, 6 bins"),
    ("student R-lin", "R-lin (24 Nov)"),
    ("student R-mlp", "R-mlp (24 Nov)"),
    ("student C-mlp", "C-mlp (24 Nov)"),
)
SLOT_NAMES = (("area", "area"), ("food", "food"), ("pricerange", "price"))
TAG_NAMES = {"long": "long turn (20+ tokens)", "above_clip": "teacher's T above the clip",
             "class:minus": "hypothesis with one slot removed", "class:contra": "contradicting hypothesis",
             "class:G": "gold goal", "class:broad": "broad hypothesis", "held_out_food": "held-out food",
             "natural_typo": "natural typo", "far_from_samples": "far from the samples", "negation": "negation"}


def _load(path: Path) -> dict | None:
    return read_json(path) if path.exists() else None


def cell_name(cell: str) -> str:
    ref, aug = cell.split("|")
    return f"{ref}, aug {aug}"


def domains_of(label: str) -> tuple[str, ...]:
    """A student label's training domains: the suffix after the last '-' when every part names a domain."""
    last = label.rsplit("-", 1)[-1]
    parts = tuple(last.split("+"))
    return parts if all(part in DOMAIN_NAMES for part in parts) else ("restaurant",)


def config_of(label: str) -> str:
    """A student label without its training-domains suffix: its configuration (reference, aug, seed)."""
    head, _, last = label.rpartition("-")
    return head if head and all(part in DOMAIN_NAMES for part in last.split("+")) else label


def cell_of(config: str) -> str | None:
    """'R-mlp none-augon-20261124' -> 'none|on' (None for a label without the C2 configuration)."""
    found = re.search(r"\b(none|broad|chat)-aug(on|off)-\d+$", config)
    return None if found is None else f"{found.group(1)}|{found.group(2)}"


def config_name(config: str) -> str:
    cell = cell_of(config)
    return config if cell is None else cell_name(cell)


ROLES = ("restaurant-only", "ALL", "LODO-r", "LODO-m", "LODO-v")
# Part D's configuration as the user set it (decisions, 22 Dec: section 5.3's none|on changed to chat|on);
# metrics_c.json keeps the rule's own choice.
USER_CHOICE = "chat|on"


def ordered_runs(d3: dict | None, grid: dict | None) -> list[tuple[str, dict]]:
    """metrics_d3's runs by configuration (Part D's configuration first: the user's choice, else section 5.3's;
    then by label) and then by role."""
    choice = USER_CHOICE or _get(grid, "part_d_config", "choice")
    rank = lambda label: (0 if cell_of(config_of(label)) == choice else 1, config_of(label),
                          ROLES.index(run_role(label)) if run_role(label) in ROLES else len(ROLES), label)
    return sorted((d3 or {}).get("runs", {}).items(), key=lambda item: rank(item[0]))


def run_role(label: str) -> str:
    domains = set(domains_of(label))
    if domains == {"restaurant"}:
        return "restaurant-only"
    if domains == {"restaurant", "mdkg", "vh"}:
        return "ALL"
    held = ({"restaurant", "mdkg", "vh"} - domains).pop() if len(domains) == 2 else None
    return {"restaurant": "LODO-r", "mdkg": "LODO-m", "vh": "LODO-v"}.get(held, label)


# ---------------------------------------------------------------- figures


def figure_bin_width(plt, a1: dict, out: Path) -> list[Path]:
    kinds = (("para1", "paraphrase (para1)"), ("hrewording", "hypothesis rewording"))
    figure, ax = plt.subplots(figsize=(7.6, 4.8))
    rows = []
    offsets = {"0.1": (-7, -11, "right"), "0.25": (-6, 7, "right"), "0.5": (-6, -13, "right"), "1.0": (8, -3, "left"),
               "2.0": (8, -3, "left"), "3.0": (8, -3, "left")}
    for index, (kind, name) in enumerate(kinds):
        xs, ys, shown = [], [], []
        for width in WIDTHS:
            block = _get(a1, "widths", width, "fixed")
            flip, accuracy = _get(block, "kinds", kind, "flip"), _get(block, "accuracy", "mean_log_p_goal")
            if not flip or not accuracy:
                continue
            xs.append(flip["mean"])
            ys.append(accuracy["mean"])
            shown.append(width)
            rows.append({"kind": kind, "score": f"bins w={width}", "flip": flip["mean"], "flip_low": flip["ci95"][0],
                         "flip_high": flip["ci95"][1], "mean_log_p_goal": accuracy["mean"],
                         "mean_log_p_goal_low": accuracy["ci95"][0], "mean_log_p_goal_high": accuracy["ci95"][1]})
        ax.plot(xs, ys, color=SLOTS[index], marker=MARKS[index], linewidth=2, markersize=7,
                markeredgecolor=INK["surface"], markeredgewidth=1, label=f"{name}: bins of width w", zorder=3)
        flip = _get(a1, "continuous", "kinds", kind, "flip")
        accuracy = _get(a1, "continuous", "accuracy", "mean_log_p_goal")
        if flip and accuracy:
            ax.scatter([flip["mean"]], [accuracy["mean"]], marker="*", s=190, color=SLOTS[index],
                       edgecolors=INK["primary"], linewidths=0.8, zorder=4, label=f"{name}: continuous score")
            rows.append({"kind": kind, "score": "continuous", "flip": flip["mean"], "flip_low": flip["ci95"][0],
                         "flip_high": flip["ci95"][1], "mean_log_p_goal": accuracy["mean"],
                         "mean_log_p_goal_low": accuracy["ci95"][0], "mean_log_p_goal_high": accuracy["ci95"][1]})
        if index == 0:
            for width, x, y in zip(shown, xs, ys):
                dx, dy, align = offsets[width]
                text = "w = 1 (24 Nov's 6 bins)" if width == "1.0" else f"w = {float(width):g}"
                ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=align, fontsize=8,
                            color=INK["secondary"])
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))
    ax.set_xlabel("human pairs whose top goal changes (fixed edges)", fontsize=8)
    ax.set_ylabel("mean log P(true goal), nats (higher is better)", fontsize=8)
    handles, names = ax.get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    ax.set_title("Bin width against robustness and accuracy (w in units of the teacher's sigma)", fontsize=10,
                 color=INK["primary"])
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    write_csv(out / "fig1_bin_width.csv", rows)
    paths = _save(figure, out / "fig1_bin_width")
    plt.close(figure)
    return paths


def figure_outliers(plt, a2: dict, out: Path) -> list[Path]:
    pairs = _get(a2, "figure", "pairs") or []
    if not pairs:
        return []
    counts: dict[str, int] = {}
    for _, _, tag in pairs:
        if tag:
            counts[tag] = counts.get(tag, 0) + 1
    named = [tag for tag, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))][:3]
    group = lambda tag: None if tag is None else (tag if tag in named else "other")
    figure, ax = plt.subplots(figsize=(6.4, 5.6))
    rest = [(t, hat) for t, hat, tag in pairs if tag is None]
    ax.scatter([t for t, _ in rest], [hat for _, hat in rest], s=6, color=INK["axis"], linewidths=0, zorder=2,
               label=f"other pairs ({len(rest):,})")
    for index, name in enumerate(named + ["other"]):
        points = [(t, hat) for t, hat, tag in pairs if group(tag) == name]
        if not points:
            continue
        color = SLOTS[index] if name != "other" else INK["secondary"]
        label = TAG_NAMES.get(name, name) if name != "other" else "top 50, other tag"
        ax.scatter([t for t, _ in points], [hat for _, hat in points], s=42, color=color, marker=MARKS[index],
                   edgecolors=INK["surface"], linewidths=1, zorder=3, label=f"{label} ({len(points)})")
    low = min(min(t, hat) for t, hat, _ in pairs)
    high = max(max(t, hat) for t, hat, _ in pairs)
    ax.plot([low, high], [low, high], color=INK["muted"], linewidth=1, linestyle=DASHED, zorder=1)
    clip = _get(a2, "scheme", "clip")
    if clip:
        for value in clip:
            ax.axvline(value, color=INK["muted"], linewidth=0.8, linestyle=":", zorder=1)
        ax.annotate("clip", (clip[1], high), xytext=(3, -10), textcoords="offset points", fontsize=8,
                    color=INK["secondary"])
    ax.set_xlabel("teacher's T (unclipped)", fontsize=8)
    ax.set_ylabel("R-mlp's predicted T", fontsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title("R-mlp against its teacher: the 50 largest gaps by main tag", fontsize=10, color=INK["primary"])
    write_csv(out / "fig2_outliers.csv", [{"T": t, "T_hat": hat, "main_tag": tag or ""} for t, hat, tag in pairs])
    paths = _save(figure, out / "fig2_outliers")
    plt.close(figure)
    return paths


def negation_scorers(b: dict | None, c3: dict | None, grid: dict | None) -> list[tuple[str, str, dict]]:
    """(key, label, negation block): Part B's scorers, then each grid cell's run at seed 20261216."""
    found = [(key, label, b["negation"][key]) for key, label in NEG_SCORERS if b and key in b.get("negation", {})]
    for cell in CELLS:
        key = _get(grid, "cells", cell, "runs", "20261216")
        block = _get(c3, "students", key) if key else None
        if not block:
            continue
        from robust_likelihood.multiwoz.wk_student_eval import primary

        negation = _get(block, "negation", primary(key))
        if negation:
            found.append((key, f"R-mlp {cell_name(cell)} (15 Dec)", negation))
    return found


def figure_negation(plt, scorers: list[tuple[str, str, dict]], out: Path) -> list[Path]:
    if not scorers:
        return []
    figure, axes = plt.subplots(1, 3, figsize=(11, 0.42 * len(scorers) + 1.6), sharey=True)
    rows = []
    positions = list(range(len(scorers)))[::-1]
    for ax, (slot, slot_label) in zip(axes, SLOT_NAMES):
        for index, (field, name) in enumerate((("median_delta_neg", "negated (\"not X\")"),
                                               ("median_delta_aff", "affirmed (\"X, please\")"))):
            offset = 0.14 if index == 0 else -0.14
            for y, (key, label, block) in zip(positions, scorers):
                found = _get(block, "by_slot", slot, field)
                if not found or found.get("median") is None:
                    continue
                interval = found.get("ci95") or [found["median"], found["median"]]
                ax.errorbar([found["median"]], [y + offset], xerr=[[found["median"] - interval[0]],
                                                                   [interval[1] - found["median"]]],
                            color=SLOTS[index], marker=MARKS[index], markersize=6, linewidth=0, elinewidth=1.4,
                            capsize=0, markeredgecolor=INK["surface"], markeredgewidth=1,
                            label=name if (y == positions[0] and slot == "area") else None)
                rows.append({"scorer": label, "slot": slot, "delta": field, "median": found["median"],
                             "low": interval[0], "high": interval[1],
                             "negation_respected": _get(block, "by_slot", slot, "negation_respected", "mean")})
        ax.axvline(0, color=INK["secondary"], linewidth=0.9)
        ax.set_title(slot_label, fontsize=9, color=INK["primary"])
        ax.set_xlabel("median change in log P, nats\n(B+X against B's other values)", fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([label for _, label, _ in scorers], fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    figure.suptitle("Negation and affirmation: below 0 means \"not X\" made X less likely, as it should "
                    "(item-bootstrap 95% intervals)", fontsize=10, color=INK["primary"])
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    write_csv(out / "fig3_negation.csv", rows)
    paths = _save(figure, out / "fig3_negation")
    plt.close(figure)
    return paths


def figure_grid(plt, grid: dict | None, out: Path) -> list[Path]:
    cells = [cell for cell in CELLS if cell in (grid or {}).get("cells", {})]
    if not cells:
        return []
    panels = (("flip:para1", "para1: top goal changes", True), ("flip:typo1", "typo1: top goal changes", True),
              ("flip:fill2", "fill2: top goal changes", True), ("size_kept_named", "size principle kept (named)", False))
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    rows = []
    positions = list(range(len(cells)))[::-1]
    for ax, (metric, title, rate) in zip(axes, panels):
        for y, cell in zip(positions, cells):
            block = grid["cells"][cell]
            index = 0 if cell.endswith("|off") else 1
            values = [found.get(metric) for found in block["values"].values() if found.get(metric) is not None]
            mean = block["mean"].get(metric)
            if mean is None:
                continue
            ax.plot([min(values), max(values)], [y, y], color=SLOTS[index], linewidth=1.6, zorder=2)
            ax.scatter([mean], [y], color=SLOTS[index], marker=MARKS[index], s=40, edgecolors=INK["surface"],
                       linewidths=1, zorder=3, label=("augmentation off" if index == 0 else "augmentation on")
                       if metric == "flip:para1" else None)
            rows.append({"cell": cell, "metric": metric, "mean": mean, "low": min(values), "high": max(values),
                         "seeds": len(values)})
        if rate:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{100 * value:.1f}%"))
        else:
            ax.axvline(1.0, color=INK["muted"], linewidth=0.9, linestyle=DASHED)
        ax.set_title(title, fontsize=9, color=INK["primary"])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([f"{cell.split('|')[0]}, aug {cell.split('|')[1]}" for cell in cells], fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    figure.legend(unique.values(), unique.keys(), loc="lower center", ncol=2, fontsize=8, frameon=False,
                  bbox_to_anchor=(0.5, -0.03))
    figure.suptitle("Part C grid, R-mlp: seed mean (dot) and the two seeds' range (line)", fontsize=10,
                    color=INK["primary"])
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    write_csv(out / "fig4_grid.csv", rows)
    paths = _save(figure, out / "fig4_grid")
    plt.close(figure)
    return paths


def run_name(label: str) -> str:
    """'ALL (none, aug on)': a Part D run's role and configuration."""
    return f"{run_role(label)} ({config_name(config_of(label))})"


def clips_rows(d3: dict | None, phase3: dict | None, grid: dict | None = None) -> list[tuple[str, str, dict]]:
    """(label, sigma variant, {domain: {"clips": block, "language_only": block}}) for figure 5 and the table."""
    found = []
    for model, name in BASELINES:
        blocks = {domain: {method: _get(phase3, "models", model, domain, method, "p_true")
                           for method in ("clips", "language_only")} for domain in CLIPS_DOMAINS}
        if any(block["clips"] for block in blocks.values()):
            found.append((name, "", blocks))
    for label, run in ordered_runs(d3, grid):
        for variant in ("oracle", "transferred"):
            block = run["variants"].get(variant)
            if not block:
                continue
            found.append((run_name(label), variant,
                          {domain: {method: _get(block, domain, "p_true", method) for method in ("clips", "language_only")}
                           for domain in CLIPS_DOMAINS if domain in block}))
    return found


def figure_clips(plt, rows_in: list[tuple[str, str, dict]], out: Path) -> list[Path]:
    if not rows_in:
        return []
    labels = [f"{label}{', ' + variant + ' sigma' if variant else ''}" for label, variant, _ in rows_in]
    figure, axes = plt.subplots(1, 2, figsize=(11, 0.4 * len(rows_in) + 1.8), sharey=True)
    rows = []
    positions = list(range(len(rows_in)))[::-1]
    action_only = {"mdkg": 0.31, "vh": 0.25}
    for ax, domain in zip(axes, CLIPS_DOMAINS):
        for index, (method, name) in enumerate((("clips", "actions + instructions (CLIPS)"),
                                                ("language_only", "instructions only"))):
            offset = 0.14 if index == 0 else -0.14
            for y, label, (_, _, blocks) in zip(positions, labels, rows_in):
                found = _get(blocks, domain, method)
                if not found or found.get("mean") is None:
                    continue
                interval = found.get("ci95") or [found["mean"], found["mean"]]
                ax.errorbar([found["mean"]], [y + offset], xerr=[[found["mean"] - interval[0]],
                                                                 [interval[1] - found["mean"]]],
                            color=SLOTS[index], marker=MARKS[index], markersize=6, linewidth=0, elinewidth=1.4,
                            capsize=0, markeredgecolor=INK["surface"], markeredgewidth=1,
                            label=name if (y == positions[0] and domain == "mdkg") else None)
                rows.append({"row": label, "domain": domain, "method": method, "mean": found["mean"],
                             "low": interval[0], "high": interval[1]})
        ax.axvline(action_only[domain], color=INK["muted"], linewidth=0.9, linestyle=DASHED)
        ax.text(action_only[domain], 1.01, " actions only", transform=ax.get_xaxis_transform(), fontsize=8,
                color=INK["secondary"], va="bottom")
        ax.set_xlim(left=min(action_only[domain], ax.get_xlim()[0]) - 0.03)
        ax.set_title(DOMAIN_NAMES[domain], fontsize=9, color=INK["primary"], pad=18)  # above "actions only"
        ax.set_xlabel("mean P(true goal)", fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels, fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    figure.suptitle("CLIPS goal inference with each scorer swapped in (problem-bootstrap 95% intervals)",
                    fontsize=10, color=INK["primary"])
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    write_csv(out / "fig5_clips.csv", rows)
    paths = _save(figure, out / "fig5_clips")
    plt.close(figure)
    return paths


def write_figures(out: Path, found: dict) -> list[Path]:
    plt = _pyplot()
    paths = []
    if found["a1"]:
        paths += figure_bin_width(plt, found["a1"], out)
    if found["a2"]:
        paths += figure_outliers(plt, found["a2"], out)
    paths += figure_negation(plt, negation_scorers(found["b"], found["c3"], found["c"]), out)
    paths += figure_grid(plt, found["c"], out)
    paths += figure_clips(plt, clips_rows(found["d3"], found["phase3"], found["c"]), out)
    return paths


# ---------------------------------------------------------------- Part D predictions


def restaurant_values(c3: dict | None, label: str) -> dict | None:
    """The C3 metrics of a run in metrics_c3, by its label (the key student-eval gives it)."""
    from robust_likelihood.multiwoz.dec_grid import run_values

    block = (c3 or {}).get("students", {}).get(label)
    return None if block is None else run_values(label, block)


def part_d_predictions(found: dict) -> list[dict]:
    """P-D1..P-D5 for each configuration in metrics_d3, each against its own restaurant-only run. With more
    than one configuration (21 Dec: none + aug on and chat + aug on) each id names its configuration, Part D's
    own (the user's chat + aug on, 22 Dec) first."""
    d3 = found["d3"]
    if not d3:
        return []
    groups: dict[str, dict[str, tuple[str, dict]]] = {}
    for label, run in ordered_runs(d3, found["c"]):
        groups.setdefault(config_of(label), {})[run_role(label)] = (label, run)
    out = []
    for config, by_role in groups.items():
        rows = _part_d_predictions(by_role, found["restaurant"], found["phase3"], found["phase4"])
        for row in rows:
            row["config"] = config
            if len(groups) > 1:
                row["id"] = f"{row['id']} ({config_name(config)})"
        out += rows
    return out


def _part_d_predictions(by_role: dict[str, tuple[str, dict]], c3: dict | None, phase3: dict | None,
                        phase4: dict | None) -> list[dict]:
    out = []
    rest = by_role.get("restaurant-only")
    everything = by_role.get("ALL")
    if everything and rest:
        mine, theirs = restaurant_values(c3, everything[0]), restaurant_values(c3, rest[0])
        if mine and theirs:
            kinds = ("para1", "typo1", "typo2", "fill2", "hypothesis rewording")
            gaps = {kind: mine[f"flip:{kind}"] - theirs[f"flip:{kind}"] for kind in kinds
                    if mine.get(f"flip:{kind}") is not None and theirs.get(f"flip:{kind}") is not None}
            rho = None if mine["spearman"] is None or theirs["spearman"] is None else mine["spearman"] - theirs["spearman"]
            out.append({"id": "P-D1", "statement": "ALL matches restaurant-only on restaurant: Spearman within 0.02, "
                        "flips within 1 point", "value": {"spearman": rho, "flips": gaps},
                        "pass": rho is not None and abs(rho) <= 0.02 and len(gaps) == len(kinds)
                        and all(abs(gap) <= 0.01 for gap in gaps.values())})
    if everything:
        block = everything[1]["variants"].get("oracle") or {}
        gaps = {domain: _get(block, domain, "p_true", "clips", "mean") for domain in CLIPS_DOMAINS}
        reference = {domain: _get(phase3, "models", "qwen3_8b", domain, "clips", "p_true", "mean")
                     for domain in CLIPS_DOMAINS}
        r = _get(block, "mdkg", "goal_correlation", "r")
        r8 = _get(phase3, "models", "qwen3_8b", "mdkg", "clips", "goal_correlation", "r")
        diffs = {domain: None if gaps[domain] is None or reference[domain] is None else gaps[domain] - reference[domain]
                 for domain in CLIPS_DOMAINS}
        out.append({"id": "P-D2", "statement": "ALL on CLIPS: P(g_true) within 0.03 of Qwen3-8B-Base in both domains; "
                    "mDKG goal r within 0.05 of 8B's", "value": {"p_true_minus_8b": diffs, "goal_r": r, "goal_r_8b": r8},
                    "pass": all(value is not None and abs(value) <= 0.03 for value in diffs.values())
                    and r is not None and r8 is not None and abs(r - r8) <= 0.05})
    held = {"LODO-m": ("mdkg", 0.55), "LODO-v": ("vh", 0.50)}
    values = {}
    for role, (domain, bar) in held.items():
        if role in by_role:
            values[role] = _get(by_role[role][1], "variants", "transferred", domain, "p_true", "clips", "mean")
    if values:
        out.append({"id": "P-D3", "statement": "held out, transferred sigma: LODO-m P(g_true) on mDKG >= 0.55; "
                    "LODO-v on VH >= 0.50", "value": values,
                    "pass": len(values) == 2 and all(values[role] is not None and values[role] >= held[role][1]
                                                     for role in values)})
    if "LODO-r" in by_role:
        mine = restaurant_values(c3, by_role["LODO-r"][0])
        rho = mine and mine.get("spearman")
        out.append({"id": "P-D4", "statement": "LODO-r reaches Spearman >= 0.5 with the restaurant teacher",
                    "value": rho, "pass": rho is not None and rho >= 0.5})
    if everything:
        block = everything[1]["variants"].get("oracle") or {}
        compared = {}
        for kind in ("para1", "typo1", "fill1"):
            for domain in CLIPS_DOMAINS:
                mine = _get(block, domain, "robustness", kind, "argmax_flip", "rate")
                theirs = _get(phase4, "models", "qwen3_8b", domain, kind, "argmax_flip", "rate")
                compared[f"{domain}:{kind}"] = {"ALL": mine, "qwen3_8b": theirs}
        out.append({"id": "P-D5", "statement": "on CLIPS, ALL flips no more often than qwen3_8b under para1, typo1, fill1",
                    "value": compared, "pass": all(pair["ALL"] is not None and pair["qwen3_8b"] is not None
                                                   and pair["ALL"] <= pair["qwen3_8b"] for pair in compared.values())})
    return out


# ---------------------------------------------------------------- tables


def part_a(a1: dict | None, a2: dict | None) -> list[str]:
    parts = ["## Part A: why bins hurt, and the student's outliers", ""]
    if not a1:
        return parts + ["Not run.", ""]
    rows = []
    for name, block in [("continuous", a1["continuous"])] + [(f"bins, w = {float(width):g}", a1["widths"][width]["fixed"])
                                                             for width in WIDTHS if width in a1["widths"]]:
        flip = lambda kind: _get(block, "kinds", kind, "flip", "mean")
        rows.append([name + (" (24 Nov)" if name == "bins, w = 1" else ""), pct(flip("para1")), pct(flip("hrewording")),
                     pct(flip("typo1")), num(_get(block, "accuracy", "mean_log_p_goal", "mean")),
                     pct(_get(block, "accuracy", "top1", "mean"))])
    parts += ["**A1. Bin width** (fixed edges; the teacher is cent1B, w in units of its sigma). Flip: share of human "
              "pairs whose top goal changes.", "",
              table(["Score", "para1 flip", "hyp. rewording flip", "typo1 flip", "mean log P(G)", "top-1"], rows), "",
              "Figure: `fig1_bin_width.png`.", ""]
    if a2:
        enrichment = _get(a2, "students", "R-mlp", "enrichment") or {}
        tags = sorted((tag for tag, block in enrichment.items() if block.get("top")), key=lambda tag: -enrichment[tag]["ratio"])
        rows = [[TAG_NAMES.get(tag, tag), f"{enrichment[tag]['top']} / 50", pct(enrichment[tag]["share_all"]),
                 f"{enrichment[tag]['ratio']:.1f} [{enrichment[tag]['ratio_ci95'][0]:.1f}, "
                 f"{enrichment[tag]['ratio_ci95'][1]:.1f}]"] for tag in tags]
        students = a2.get("students", {})
        parts += ["**A2. R-mlp's 50 largest gaps to its teacher**, by tag (enrichment: share in the top 50 over the "
                  "share in all 2,355 pairs; item-bootstrap interval).", "",
                  table(["Tag", "Top 50", "All pairs", "Enrichment"], rows), "",
                  "Teacher idiosyncratic (the student is closer than the teacher to both OSim-8B-Mid and UserLM-8B): "
                  + ", ".join(f"{run} {pct(block['teacher_idiosyncratic_share'])}" for run, block in students.items())
                  + ". Top-50 overlap (Jaccard): " + ", ".join(f"{pair} {value:.2f}"
                                                              for pair, value in a2.get("jaccard", {}).items())
                  + ". Figure: `fig2_outliers.png`.", ""]
    return parts


def part_b(b: dict | None) -> list[str]:
    parts = ["## Part B: a null reference, and negations", ""]
    if not b:
        return parts + ["Not run.", ""]
    refs = _get(b, "references", "references") or {}
    rows = []
    for ref in REFS:
        block = refs.get(ref)
        if not block:
            continue
        change = 1 - _get(block, "widths", "1.0", "fixed", "kinds", "typo1", "bin_agreement", "mean")
        para = 1 - _get(block, "widths", "1.0", "fixed", "kinds", "para1", "bin_agreement", "mean")
        rows.append([ref, num(block["H"]), num(block["sigma"]), num(_get(block, "stats", "var_ratio"), 3), pct(change),
                     pct(para), num(_get(block, "size", "w1", "size_kept", "named")),
                     num(_get(block, "size", "w1", "contra_log_bf"))])
    parts += ["**B1. References.** Var ratio: Var(s) / Var(S) over the matched samples, the utterance-only variance "
              "a reference leaves. Bin change: share of human pairs whose bin changes at w = 1 (6 bins).", "",
              table(["Reference", "H", "sigma", "Var ratio", "typo1 bin change", "para1 bin change",
                     "size kept (named, 6 bins)", "contra log BF (6 bins)"], rows), "",
              "The continuous posteriors are the same under every reference (max |Delta log P| "
              + ", ".join(f"{ref} {block['max_abs_delta_log_p']:.0e}"
                          for ref, block in (_get(b, "references", "continuous_posteriors_vs_broad") or {}).items())
              + ", P-B1).", ""]
    rows = []
    for key, label in NEG_SCORERS:
        block = _get(b, "negation", key)
        if not block:
            continue
        rows.append([label, pct(block["negation_respected"]["mean"]), pct(block["mention_bias"]["mean"]),
                     pct(block["affirmation_respected"]["mean"]), pct(block["x_ranks_last"]["mean"])]
                    + [pct(_get(block, "by_slot", slot, "negation_respected", "mean")) for slot, _ in SLOT_NAMES])
    parts += ["**B2. Negations** (272 units; each negation rate over 544 unit-templates). Respected: \"not X\" lowers "
              "B+X against B's other values; mention bias: it raises it.", "",
              table(["Scorer", "negation respected", "mention bias", "affirmation respected", "B+X ranks last",
                     "respected: area", "food", "price"], rows), "",
              "Figure: `fig3_negation.png`.", ""]
    return parts


def part_c(c1: dict | None, grid: dict | None) -> list[str]:
    parts = ["## Part C: augmentation instead of centering", ""]
    if c1:
        share = c1.get("variant_share", {})
        per = c1.get("variants_per_sample", {})
        parts += [f"**C1. Augmentation data.** {c1['usable_samples']:,} training samples. Share with a valid variant: "
                  + ", ".join(f"{kind} {pct(share[kind])}" for kind in ("typo1", "typo2", "fill1", "fill2", "para")
                              if kind in share)
                  + ". Valid variants per sample: " + ", ".join(f"{count} for {per[count]:,}" for count in
                                                                sorted(per, key=int, reverse=True))
                  + ". The filler bank shares no sentence with either test set.", ""]
    if not grid or not grid.get("cells"):
        return parts + ["The grid has not run yet.", ""]
    metrics = (("spearman", "Spearman", lambda v: num(v, 3)), ("size_kept_named", "size kept", num),
               ("contra_log_bf", "contra log BF", num), ("mean_log_p_goal", "mean log P(G)", num),
               ("flip:para1", "para1", pct), ("flip:typo1", "typo1", pct), ("flip:fill2", "fill2", pct),
               ("flip:hypothesis rewording", "hyp. rew.", pct), ("negation_respected", "neg. respected", pct))
    rows = []
    for cell in CELLS:
        block = grid["cells"].get(cell)
        if not block:
            continue
        line = [cell_name(cell), ", ".join(sorted(block["runs"]))]
        for metric, _, show in metrics:
            mean, spread = block["mean"].get(metric), block["spread"].get(metric)
            line.append(show(mean) + ("" if spread is None else f" ±{show(spread).rstrip('%')}"))
        rows.append(line)
    parts += ["**C3. The grid** (R-mlp, primary score). Seed mean ± seed spread (|seed 1 - seed 2|). Flips: share of "
              "human pairs whose top goal changes.", "",
              table(["Cell", "seeds"] + [name for _, name, _ in metrics], rows), "",
              "Missing cells: " + (", ".join(grid.get("missing_cells") or []) or "none") + ". Figure: `fig4_grid.png`.",
              ""]
    return parts


def part_d(d1: dict | None, d3: dict | None, c3: dict | None, phase3: dict | None, phase4: dict | None,
           grid: dict | None = None) -> list[str]:
    parts = ["## Part D: CLIPS as domains 2 and 3", ""]
    if d1:
        rows = []
        for domain in CLIPS_DOMAINS:
            for ref, block in (_get(d1, "stats", domain) or {}).items():
                rows.append([DOMAIN_NAMES[domain], ref, num(block.get("H")), num(block.get("sigma")),
                             "[" + ", ".join(num(value) for value in block.get("clip", [])) + "]",
                             num(block.get("var_ratio"), 3)])
        parts += ["**D1. Pools** (each domain's own samples).", "",
                  table(["Domain", "Reference", "H", "sigma", "clip", "Var ratio"], rows), ""]
    if not d3:
        return parts + ["The students have not been swapped into CLIPS yet.", ""]
    rows = []
    for label, variant, blocks in clips_rows(d3, phase3, grid):
        line = [label, variant or "–"]
        for domain in CLIPS_DOMAINS:
            line += [num(_get(blocks, domain, method, "mean")) for method in ("clips", "language_only")]
        rows.append(line)
    parts += ["**D3. Goal inference** (mean P(true goal)).", "",
              table(["Scorer", "sigma", "mDKG CLIPS", "mDKG language", "VH CLIPS", "VH language"], rows), ""]
    rows = []
    for model, name in BASELINES:
        line = [name, "–", num(_get(phase3, "models", model, "mdkg", "clips", "goal_correlation", "r"))]
        for domain in CLIPS_DOMAINS:
            line += [pct(_get(phase4, "models", model, domain, kind, "argmax_flip", "rate")) for kind in ("para1", "typo1", "fill1")]
        rows.append(line)
    for label, run in ordered_runs(d3, grid):
        for variant, block in run["variants"].items():
            line = [run_name(label), variant, num(_get(block, "mdkg", "goal_correlation", "r"))]
            for domain in CLIPS_DOMAINS:
                line += [pct(_get(block, domain, "robustness", kind, "argmax_flip", "rate")) for kind in ("para1", "typo1", "fill1")]
            rows.append(line)
    parts += ["**Human correlation and robustness** (argmax flips of P(goal) under each perturbation).", "",
              table(["Scorer", "sigma", "mDKG goal r", "mDKG para1", "typo1", "fill1", "VH para1", "typo1", "fill1"], rows),
              "", "Figure: `fig5_clips.png`.", ""]
    rows = []
    for label, _ in ordered_runs(d3, grid):
        values = restaurant_values(c3, label)
        if values:
            rows.append([run_name(label), num(values["spearman"], 3), num(values["size_kept_named"]),
                         pct(values["flip:para1"]), pct(values["flip:typo1"]), pct(values["flip:fill2"]),
                         pct(values["negation_respected"])])
    if rows:
        parts += ["**Restaurant** (C3 metrics).", "",
                  table(["Run", "Spearman", "size kept", "para1", "typo1", "fill2", "neg. respected"], rows), ""]
    return parts


def scorecard(predictions: list[dict]) -> list[str]:
    rows = [[item["id"], item["statement"], "pass" if item["pass"] else "fail"] for item in predictions]
    return ["## Prediction scorecard", "", table(["ID", "Prediction", "Result"], rows) if rows else "None yet.", ""]


def summary_markdown(found: dict) -> str:
    parts = ["# Week of 15 Dec: why bins hurt, student outliers, a null reference, augmentation, and a second domain",
             ""]
    if found["headline"]:
        parts += found["headline"] + [""]
    parts += ["Plan: `docs/week_dec15_plan.md`; decisions, interpretations and deviations: "
              "`docs/week_dec15_decisions.md`. Intervals: item bootstrap, 2,000 replicates, seed 20261215, unless "
              "a table says otherwise.", ""]
    parts += part_a(found["a1"], found["a2"])
    parts += part_b(found["b"])
    parts += part_c(found["c1"], found["c"])
    parts += part_d(found["d1"], found["d3"], found["restaurant"], found["phase3"], found["phase4"], found["c"])
    predictions = []
    for key in ("a1", "a2", "b", "c"):
        predictions += (found[key] or {}).get("predictions", [])
    predictions += part_d_predictions(found)
    parts += scorecard(predictions)
    if found["discussion"]:
        parts += [found["discussion"].strip(), ""]
    return "\n".join(parts)


def gather(root: Path, out: Path) -> dict:
    found = {key: _load(out / f"metrics_{key}.json") for key in ("a1", "a2", "b", "c1", "c3", "c", "d1", "d2", "d3")}
    # Restaurant metrics of every run Part D names: the restaurant-only runs (metrics_c3) and the Part D runs
    # (metrics_d2, student-eval of the 8 multi-domain runs).
    found["restaurant"] = {"students": {**(found["c3"] or {}).get("students", {}),
                                        **(found["d2"] or {}).get("students", {})}}
    found["phase3"] = _load(root / CLIPS_OUT / "metrics_phase3.json")
    found["phase4"] = _load(root / CLIPS_OUT / "metrics_phase4.json")
    headline, discussion = out / "headline.md", out / "discussion.md"
    found["headline"] = headline.read_text(encoding="utf-8").strip().splitlines() if headline.exists() else None
    found["discussion"] = discussion.read_text(encoding="utf-8") if discussion.exists() else None
    return found


def run_dec_report(root: Path, out: Path, figures: bool = True) -> dict:
    found = gather(root, out)
    paths = write_figures(out, found) if figures else []
    (out / "summary.md").write_text(summary_markdown(found), encoding="utf-8", newline="\n")
    predictions = part_d_predictions(found)
    return {"summary": str(out / "summary.md"), "figures": [str(path) for path in paths],
            "parts": {key: found[key] is not None for key in ("a1", "a2", "b", "c1", "c3", "c", "d1", "d2", "d3")},
            "part_d_predictions": [{key: row[key] for key in ("id", "pass")} for row in predictions]}

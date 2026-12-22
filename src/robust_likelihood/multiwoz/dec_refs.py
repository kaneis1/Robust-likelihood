"""Week of 15 Dec, Part B3 (docs/week_dec15_plan.md): the references compared on the teacher, and B2's metrics.

A reference r gives the statistic s_r(x | h) = S(x | h) - S(x | r) (none: s = S; broad: cent). Its pool
statistics H_r and sigma_r are the moments over the 463 clean texts' own samples, uniform weights
(typv0.pool_stats), and its clip bounds the pooled 0.5% and 99.5% quantiles of T_r = (s_r - H_r) / sigma_r.
The score of a cell is -(H_r + sigma_r * c_b) binned (w = 1, cent1B:6bins' edges) or -(H_r + sigma_r * T_r)
continuous. A reference that does not depend on h shifts every hypothesis of an utterance alike, so the
continuous posteriors of all references are the same (P-B1, a code check).

Where each S(x | r) comes from (qwen3_base·F):
- broad: Phase 2 (the broad|impl probe row, the samples' S_broad), urewrite's broad row, uperturb's
  co-batched broad row;
- chat, help: the refscore run (samples, human turns, and the co-batched uperturb and urewrite groups).
- all (Part F, dec_all): its own refscore run. Each reference comes from the newest finished full sim-dec run
  that scored it (dec_ref_runs), so a later run that scores only `all` leaves chat and help where they were.
The original turn's cells use the human score of the reference; para1 and para2 rewrites and the uperturb
units use their group's (an uperturb original its co-batched S_orig). Hypothesis rewording keeps the
original turn, so its reference score.
"""

from __future__ import annotations

import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.multiwoz.claim1 import H_KINDS, ORIGINAL, ItemBoot, item_meta, posterior_classes
from robust_likelihood.multiwoz.dec_binning import CO_BATCHED, KINDS, SEED, binned, manifest_name, scheme, sweep
from robust_likelihood.storage import read_json, read_jsonl, write_json

REPLICATES = 2000
REFS = ("none", "broad", "chat", "help", "all")
BROAD = "broad|impl"
REF_KINDS = ("para1", "para2")
CLIP = (0.005, 0.995)


def discover_dec(run_dirs: list[Path]) -> dict[str, dict[str, Path]]:
    """label -> part -> the newest finished sim-dec run carrying that part (smoke and item-limited runs left out)."""
    found: dict[str, dict[str, Path]] = {}
    for run_dir in sorted(run_dirs):
        path = run_dir / "manifest.json"
        if not path.exists():
            continue
        manifest = read_json(path)
        if manifest.get("kind") != "sim-dec" or "finished_at" not in manifest or manifest.get("items"):
            continue
        if run_dir.name.endswith("-smoke"):
            continue
        for part in manifest["parts"]:
            found.setdefault(f"{manifest['model_key']}|{manifest['format']}", {})[part] = run_dir
    return found


def dec_ref_runs(run_dirs: list[Path]) -> dict[str, dict[str, dict[str, Path]]]:
    """label -> part -> reference -> the newest finished full sim-dec run that scored that reference in that part
    (its manifest's references; refscore never scores broad, which is Phase 2's own)."""
    found: dict[str, dict[str, dict[str, Path]]] = {}
    for run_dir in sorted(run_dirs):
        path = run_dir / "manifest.json"
        if not path.exists() or run_dir.name.endswith("-smoke"):
            continue
        manifest = read_json(path)
        if manifest.get("kind") != "sim-dec" or "finished_at" not in manifest or manifest.get("items"):
            continue
        label = f"{manifest['model_key']}|{manifest['format']}"
        for part in manifest["parts"]:
            for name in manifest.get("references", {}):
                if part == "refscore" and name == "broad":
                    continue
                found.setdefault(label, {}).setdefault(part, {})[name] = run_dir
    return found


# ---------------------------------------------------------------- inputs


class RefInputs:
    """Every cell and sample of the teacher with its raw S and its S under each reference."""

    def __init__(self, root: Path, phase2: Path, uperturb: Path, refscore: Path | dict[str, Path],
                 derived: Path | None = None, wanted: list[str] | None = None):
        """refscore: one run (every reference it scored) or reference -> run; wanted restricts refs()."""
        from robust_likelihood.multiwoz.typv0 import Inputs

        inputs = Inputs(root, phase2, [phase2], derived, model_key="qwen3_base")
        self.inputs = inputs
        self.wanted = wanted
        pool = set(inputs.pool)
        if isinstance(refscore, dict):
            rows = []
            for run_dir in sorted(set(refscore.values())):
                rows += [row for row in read_jsonl(run_dir / "refscore.jsonl") if refscore.get(row["ref"]) == run_dir]
        else:
            rows = read_jsonl(refscore / "refscore.jsonl")
        human = {(row["item_id"], row["ref"]): row["S"] for row in rows if row["source"] == "human"}
        sampled = {(row["text"], row["sample"], row["ref"]): row["S"] for row in rows if row["source"] == "sample"}
        grouped = {(row["source"], row["item_id"], row["kind"], row["ref"]): (row["S_orig"], row["S"]) for row in rows
                   if row["source"] in ("uperturb", "urewrite")}
        names = sorted({row["ref"] for row in rows})
        self.samples: dict[str, list[dict]] = {}
        missing_samples = 0
        for row in read_jsonl(phase2 / "lm_samples.jsonl"):
            if row["text"] not in pool or row.get("S") is None:
                continue
            refs = {"none": 0.0, "broad": row["S_broad"]}
            for name in names:
                value = sampled.get((row["text"], row["sample"], name))
                if value is None:
                    missing_samples += 1
                refs[name] = value
            self.samples.setdefault(row["text"], []).append({"S": row["S"], "ref": refs})
        phase2_s = inputs.phase8_s
        cells = []

        def add(key, value, refs):
            cells.append({"key": key, "S": value, "ref": {"none": 0.0, **refs}})

        clean_items = sorted(inputs.clean)
        for row in inputs.probe:
            item, hyp = row["item_id"], row["hyp_key"]
            add((item, hyp, ORIGINAL, ORIGINAL), phase2_s[(item, hyp)],
                {"broad": phase2_s[(item, BROAD)], **{name: human.get((item, name)) for name in names}})
        u_rows = {(row["item_id"], row["hyp_key"], row["kind"]): row["S"] for row in inputs.lm.get("urewrite", [])}
        for (item, hyp, kind), value in u_rows.items():
            if kind in REF_KINDS and item in inputs.clean and (item, BROAD, kind) in u_rows:
                add((item, hyp, ORIGINAL, kind), value,
                    {"broad": u_rows[(item, BROAD, kind)],
                     **{name: grouped.get(("urewrite", item, kind, name), (None, None))[1] for name in names}})
        for row in inputs.lm.get("hrewrite", []):
            item = row["item_id"]
            if item in inputs.clean:
                add((item, row["hyp_key"], row["kind"], ORIGINAL), row["S"],
                    {"broad": phase2_s[(item, BROAD)], **{name: human.get((item, name)) for name in names}})
        perturbed = read_jsonl(uperturb / "uperturb.jsonl")
        broad_rows = {(row["item_id"], row["kind"]): (row["S_orig"], row["S"]) for row in perturbed
                      if row["hyp_key"] == BROAD}
        for row in perturbed:
            item, kind = row["item_id"], row["kind"]
            if (item, kind) not in broad_rows:
                continue
            for side, value, uvar in ((0, row["S_orig"], f"orig:{kind}"), (1, row["S"], kind)):
                add((item, row["hyp_key"], ORIGINAL, uvar), value,
                    {"broad": broad_rows[(item, kind)][side],
                     **{name: grouped.get(("uperturb", item, kind, name), (None, None))[side] for name in names}})
        self.cells = cells
        self.names = names
        self.items = clean_items
        self.checks = {"samples_without_ref_score": missing_samples,
                       "cells_without_ref_score": {name: sum(1 for cell in cells if cell["ref"].get(name) is None)
                                                   for name in names}}

    def refs(self) -> list[str]:
        found = [ref for ref in REFS if ref in ("none", "broad") or ref in self.names]
        return found if self.wanted is None else [ref for ref in found if ref in self.wanted]


def reference_stats(samples: dict[str, list[dict]], ref: str) -> dict:
    """H, sigma, clip bounds and the noise cancellation of one reference over the pooled samples."""
    from robust_likelihood.multiwoz.typv0 import moments, pool_stats
    from robust_likelihood.multiwoz.wk_quantile import weighted_quantile

    values = {text: [row["S"] - row["ref"][ref] for row in rows if row["ref"][ref] is not None]
              for text, rows in samples.items()}
    found = {text: moments(found) for text, found in values.items() if moments(found)}
    mean, spread = pool_stats(found, {text: 1.0 for text in found})
    pooled = []
    for text in found:
        share = 1.0 / len(found) / len(values[text])
        pooled += [((value - mean) / spread, share) for value in values[text]]
    raw = [row["S"] for rows in samples.values() for row in rows if row["ref"][ref] is not None]
    stat = [row["S"] - row["ref"][ref] for rows in samples.values() for row in rows if row["ref"][ref] is not None]
    refs = [row["ref"][ref] for rows in samples.values() for row in rows if row["ref"][ref] is not None]
    corr = None
    if ref != "none" and statistics.pstdev(refs) > 0:
        corr = statistics.correlation(raw, refs)
    return {"H": mean, "sigma": spread, "texts": len(found), "samples": len(stat),
            "clip": [weighted_quantile(pooled, CLIP[0]), weighted_quantile(pooled, CLIP[1])],
            "var_ratio": statistics.pvariance(stat) / statistics.pvariance(raw), "corr_S_ref": corr}


def t_values(cells: list[dict], ref: str, stats: dict) -> dict:
    return {cell["key"]: (cell["S"] - cell["ref"][ref] - stats["H"]) / stats["sigma"] for cell in cells
            if cell["ref"].get(ref) is not None}


# ---------------------------------------------------------------- B3


def posteriors(scores: dict, metas: dict, items: list[str], uvars: list[str]) -> dict:
    """log P over the posterior classes of every (item, utterance variant) with all scores present."""
    found = {}
    for item in items:
        classes = posterior_classes(metas[item])
        for uvar in uvars:
            values = [scores.get((item, key, ORIGINAL, uvar)) for key in classes]
            if len(classes) < 2 or None in values:
                continue
            top = max(values)
            total = math.log(sum(math.exp(value - top) for value in values)) + top
            found[(item, uvar)] = [value - total for value in values]
    return found


def size_block(inputs, scores: dict, changed: dict, corpus_boot) -> dict:
    from robust_likelihood.multiwoz.typv0 import score_map, size_and_information

    size = size_and_information(inputs.items, score_map(scores), changed, corpus_boot)
    kept = {}
    for direction in ("named", "omitted"):
        group = size["occam"].get(f"impl|slots_mean|{direction}")
        kept[direction] = None if not group or not group.get("L_E") else group["mean_L_J"] / group["L_E"]
    return {"size_kept": kept, "contra_log_bf": size["contra_mean_log_bf"]}


def compare_references(root: Path, data: RefInputs, derived: Path | None = None) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR, load_config
    from robust_likelihood.multiwoz.typv0 import corpus_bootstrap

    derived = derived or root / DERIVED_DIR
    inputs = data.inputs
    metas = item_meta(inputs.items, inputs.probe)
    items = data.items
    boot = ItemBoot(items, REPLICATES, SEED)
    corpus_boot = corpus_bootstrap(derived, load_config(root), inputs.items)
    changed = {(row["item_id"], row["hyp_key"]): row["changed"]["slot"]
               for row in read_jsonl(derived / "probe.jsonl") if "changed" in row}
    uvars = [ORIGINAL] + list(REF_KINDS) + [f"orig:{kind}" for kind in CO_BATCHED] + list(CO_BATCHED)
    result: dict = {"references": {}, "checks": data.checks}
    logs = {}
    for ref in data.refs():
        stats = reference_stats(data.samples, ref)
        t_of = t_values(data.cells, ref, stats)
        block = sweep(t_of, stats["H"], stats["sigma"], metas, items, boot, kinds=KINDS, widths=(1.0,), offsets=0)
        continuous, _ = binned(t_of, stats["H"], stats["sigma"], None)
        fixed, bins = binned(t_of, stats["H"], stats["sigma"], scheme(1.0))
        block["stats"] = stats
        block["size"] = {"w1": size_block(inputs, fixed, changed, corpus_boot),
                         "continuous": size_block(inputs, continuous, changed, corpus_boot)}
        originals = [b for (_, _, hvar, uvar), b in bins.items() if hvar == uvar == ORIGINAL]
        block["occupancy_w1"] = [originals.count(index) / len(originals) for index in range(6)]
        result["references"][ref] = block
        logs[ref] = posteriors(continuous, metas, items, uvars)
    gaps = {}
    for ref, found in logs.items():
        if ref == "broad":
            continue
        common = set(found) & set(logs["broad"])
        gaps[ref] = {"items": len(common), "max_abs_delta_log_p": max(
            (abs(a - b) for key in common for a, b in zip(found[key], logs["broad"][key])), default=None)}
    result["continuous_posteriors_vs_broad"] = gaps
    return result


# ---------------------------------------------------------------- B2


def negation_scorers(neg_runs: dict[str, Path], ref_stats: dict[str, dict], students: list[Path],
                     ref_runs: dict[str, Path] | None = None) -> dict:
    """name -> score(unit_id, variant, hyp) for every scorer of the negation set. ref_runs (reference -> run)
    gives qwen3_base's teacher under a reference from the run that scored it, its hypothesis rows included
    (co-batched with its reference rows); without it, or for none, the label's own run."""
    from robust_likelihood.multiwoz.wk_student_eval import student_values

    found = {}
    tables: dict[Path, dict] = {}

    def table_of(run_dir: Path) -> dict:
        if run_dir not in tables:
            tables[run_dir] = {(row["unit_id"], row["variant"], row["hyp"]): row["S"]
                               for row in read_jsonl(run_dir / "negscore.jsonl")}
        return tables[run_dir]

    for label, run_dir in sorted(neg_runs.items()):
        raw = table_of(run_dir)
        found[f"raw {label}"] = (lambda table: lambda unit, variant, hyp: None if (unit, variant, hyp) not in table
                                 else -table[(unit, variant, hyp)])(raw)
        if not label.startswith("qwen3_base"):
            continue
        for ref, stats in ref_stats.items():
            raw = table_of((ref_runs or {}).get(ref, run_dir))
            ref_of = {(unit, variant): (0.0 if ref == "none" else raw.get((unit, variant, f"ref:{ref}")))
                      for unit, variant, _ in raw}
            t_of = {key: (value - ref_of[key[:2]] - stats["H"]) / stats["sigma"] for key, value in raw.items()
                    if not key[2].startswith("ref:") and ref_of.get(key[:2]) is not None}
            cont, _ = binned(t_of, stats["H"], stats["sigma"], None)
            fixed, _ = binned(t_of, stats["H"], stats["sigma"], scheme(1.0))
            for form, table in (("continuous", cont), ("w1", fixed)):
                found[f"teacher {ref} {form}"] = (lambda table: lambda unit, variant, hyp: table.get((unit, variant, hyp)))(table)
    for path in students:
        manifest = read_json(path / "manifest.json")
        rows = [row for name in ("predictions.jsonl", "predictions_neg.jsonl") if (path / name).exists()
                for row in read_jsonl(path / name) if row.get("set") == "negation"]
        if not rows:
            continue
        scheme_ = manifest["scheme"]
        primary = "expected" if isinstance(rows[0]["output"], list) else "cont"
        table = {(row["unit_id"], row["variant"], row["hyp"]): student_values(row["output"], scheme_)[primary]
                 for row in rows}
        found[f"student {manifest.get('label') or manifest['run']}"] = (
            lambda table: lambda unit, variant, hyp: table.get((unit, variant, hyp)))(table)
    return found


def predictions(result: dict) -> list[dict]:
    found = []
    refs = result.get("references", {}).get("references", {})
    gaps = result.get("references", {}).get("continuous_posteriors_vs_broad", {})
    if gaps:
        worst = max(block["max_abs_delta_log_p"] for block in gaps.values() if block["max_abs_delta_log_p"] is not None)
        found.append({"id": "P-B1", "statement": "continuous posteriors under none, broad, chat and help are identical: "
                      "max |Delta log P| < 1e-6 per item (code check)", "value": gaps, "pass": worst < 1e-6})
    ratio = {ref: refs[ref]["stats"]["var_ratio"] for ref in refs}
    if {"broad", "chat"} <= set(ratio):
        found.append({"id": "P-B2", "statement": "Var(s)/Var(S): broad < chat < 1", "value": ratio,
                      "pass": ratio["broad"] < ratio["chat"] < 1})
    change = {ref: 1 - refs[ref]["widths"]["1.0"]["fixed"]["kinds"]["typo1"]["bin_agreement"]["mean"] for ref in refs}
    if {"broad", "chat"} <= set(change):
        found.append({"id": "P-B3", "statement": "typo1 at w = 1: chat's bin-change rate within 5 points of broad's",
                      "value": change, "pass": abs(change["chat"] - change["broad"]) <= 0.05})
    neg = result.get("negation", {})
    teacher = neg.get("raw qwen3_base|F")
    if teacher:
        values = {"negation": teacher["negation_respected"]["mean"], "affirmation": teacher["affirmation_respected"]["mean"]}
        found.append({"id": "P-B4", "statement": "qwen3_base respects negation in >= 90% of units and affirmation in >= 90%",
                      "value": values, "pass": values["negation"] >= 0.9 and values["affirmation"] >= 0.9})
    students = {name: block["negation_respected"]["mean"] for name, block in neg.items()
                if name.startswith("student ") and name.split()[1] in ("R-lin", "R-mlp", "C-mlp")}
    reference = neg.get("teacher broad continuous")
    if students and reference:
        base_rate = reference["negation_respected"]["mean"]
        found.append({"id": "P-B5", "statement": "the three existing students respect negation in fewer units than their "
                      "teacher (continuous, broad), by at least 10 points", "value": {"teacher": base_rate, **students},
                      "pass": len(students) == 3 and all(value <= base_rate - 0.10 for value in students.values())})
    return found


def run_dec_refs(root: Path, *, runs: list[Path], students: list[Path], out: Path, derived: Path | None = None,
                 refs: list[str] | None = None, name: str = "metrics_b") -> dict:
    """B3 and B2's metrics, written to <name>.json and its manifest (Part F: --refs ... all --name metrics_f3)."""
    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz.dec_negation import UNITS_FILE, negation_metrics
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim_analyze import discover
    from robust_likelihood.multiwoz.wk_analyze import discover_week

    clock = time.monotonic()
    derived = derived or root / DERIVED_DIR
    phase2 = discover(runs)["qwen3_base|F"]
    uperturb = discover_week(runs)["qwen3_base|F"]["uperturb"]
    by_ref = dec_ref_runs(runs).get("qwen3_base|F", {})
    refscores = dict(by_ref.get("refscore", {}))
    if not refscores:
        raise ValueError("no finished refscore run for qwen3_base|F in the runs given")
    missing = [ref for ref in (refs or []) if ref not in ("none", "broad") and ref not in refscores]
    if missing:
        raise ValueError(f"no finished refscore run for qwen3_base|F scored {missing}")
    if refs is not None:
        refscores = {ref: path for ref, path in refscores.items() if ref in refs}
    data = RefInputs(root, phase2, uperturb, refscores, derived, wanted=refs)
    result: dict = {"references": compare_references(root, data, derived)}
    ref_stats = {ref: block["stats"] for ref, block in result["references"]["references"].items()}
    # Each label's own negation run is its newest that scored broad (B2's), so a run of `all` alone stays out
    # of every other scorer; the qwen3_base teacher under each reference uses the run that scored it.
    neg_by_ref = {label: parts.get("negscore", {}) for label, parts in dec_ref_runs(runs).items()}
    neg_runs = {label: found.get("broad") or max(found.values()) for label, found in neg_by_ref.items() if found}
    teacher_runs = {ref: path for ref, path in neg_by_ref.get("qwen3_base|F", {}).items()
                    if refs is None or ref in refs}
    units = read_jsonl(derived / UNITS_FILE)
    boot = ItemBoot(sorted({unit["item_id"] for unit in units}), REPLICATES, SEED)
    result["negation"] = {scorer: negation_metrics(units, score, boot)
                          for scorer, score in negation_scorers(neg_runs, ref_stats, students, teacher_runs).items()}
    result["predictions"] = predictions(result)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{name}.json", result)
    manifest = {"kind": "dec-refs", "git": git_state(root), "refs": data.refs(),
                "inputs": {"phase2": phase2.as_posix(), "uperturb": uperturb.as_posix(),
                           "refscore": {ref: path.as_posix() for ref, path in sorted(refscores.items())},
                           "negscore": {label: path.as_posix() for label, path in neg_runs.items()},
                           "negscore_teacher": {ref: path.as_posix() for ref, path in sorted(teacher_runs.items())},
                           "students": [path.as_posix() for path in students]},
                "bootstrap": {"replicates": REPLICATES, "seed": SEED},
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(out / f"{manifest_name(name)}.json", manifest)
    return {"out": str(out), "predictions": [{key: row[key] for key in ("id", "pass")} for row in result["predictions"]],
            "elapsed_seconds": manifest["elapsed_seconds"]}

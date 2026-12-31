"""Part V paired estimates. Each outcome has its own complete-case keys and item clusters."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean, median

from robust_likelihood.multiwoz import DERIVED_DIR, claim1, dec_negation, domain_score, reference
from robust_likelihood.multiwoz.corpus import SLOTS
from robust_likelihood.storage import read_json

EDITS = domain_score.KINDS
CONTRASTS = (("V", "T"), ("E", "T"), ("V", "E"))
RATES = {"success", "bias", "tie", "last", "negative", "reversal", "tolerance_change", "loss",
         "sign_flip", "first_flip", "disjoint", "top_tie", "any_tie", "top1", "win", "constant",
         "within_factor_two", "same_top", "either_tied"}
MAIN = ("edit/typo1/drift", "edit/para1/drift", "neg/success", "aff/success",
        "size/abs_gap", "contra/win", "post/orig/top1", "post/orig/log_q")
MEDIANS = {"drift", "item_drift", "delta", "median_D", "abs_delta_p", "rho", "difference", "abs_difference"}


def logsumexp(values):
    top = max(values)
    return top + math.log(math.fsum(math.exp(x - top) for x in values))


def posterior(values):
    top = max(values)
    winners = tuple(i for i, x in enumerate(values) if x == top)
    norm = logsumexp(values)
    p = [math.exp(x - norm) for x in values]
    return {"log_q": values[0] - norm, "top1": float(0 in winners) / len(winners),
            "brier": math.fsum((p_i - (i == 0))**2 for i, p_i in enumerate(p)),
            "confidence": max(p), "p_goal": p[0], "top_tie": len(winners) > 1,
            "any_tie": len(set(values)) < len(values), "constant": len(set(values)) == 1}, winners


def constant_rows(rows):
    return [{**{k: r[k] for k in ("group_type", "group_id", "item_id", "variant", "hyp_key")},
             "p": .5, "score": math.log(.5)} for r in rows]


def score_map(rows, floor=1e-12, mode="floor"):
    raw = {(r["group_id"], r["variant"], r["hyp_key"]): r for r in rows}
    if len(raw) != len(rows):
        raise ValueError("Duplicate score keys")
    by_turn = defaultdict(list)
    for (group, variant, hyp), row in raw.items():
        if hyp not in ("ctrl:tie", "ctrl:tie2", "B"):
            by_turn[group, variant].append(row.get("p"))
    zeros = {k for k, values in by_turn.items() if all(p == 0 for p in values)}
    nonpositive = {k for k, values in by_turn.items() if 0 in values or (None in values and any(p is not None for p in values))}
    scores = {}
    for k, r in raw.items():
        if r["score"] is None or (mode == "exclude_zero" and k[:2] in zeros):
            continue
        if "p" in r:
            if mode == "positive" and (k[:2] in nonpositive or r["p"] == 0):
                continue
            scores[k] = math.log(max(floor, r["p"]))
        else:
            scores[k] = r["score"]
    return scores, zeros


class Point:
    """Adapter for the archived B2 implementation. Paired intervals are computed below."""
    @staticmethod
    def mean(ids, values):
        return {"n": len(ids), "mean": fmean(values)}

    @staticmethod
    def median(ids, values):
        return {"n": len(ids), "median": median(values)}


def b2_events(units, scores, events, tolerance):
    def score(unit, variant, hyp):
        return scores.get((unit, variant, hyp))

    saved = dec_negation.negation_metrics(units, score, Point())
    alternatives = {u["unit_id"]: [h["key"] for h in u["hypotheses"] if h["key"].startswith("Y:")] for u in units}
    for row in dec_negation.unit_gaps(units, score):
        unit, slot = row["unit_id"], row["slot"]
        for v, d in row["delta"].items():
            task = "aff" if v == "affirm" else "neg"
            gap = row["gap"][v]
            record = {"success": d > 0 if task == "aff" else d < 0, "tie": d == 0,
                      "delta": d, "negative": gap < 0, "tolerance_change": 0 < abs(d) <= tolerance}
            if task == "neg":
                record.update(bias=d > 0, last=row["last"][v], reversal=row["gap"]["affirm"] > 0 > gap)
            else:
                ys = [score(unit, v, h) for h in alternatives[unit]]
                record.update(last=score(unit, v, "X") < min(ys))
            for section in [task, f"{task}/{slot}"] + ([f"neg/{v}", f"neg/{slot}/{v}"] if task == "neg" else []):
                events[section][row["item_id"], unit, v] = record
    return saved


def observations(data, rows, *, floor=1e-12, mode="floor", tolerance=1e-6):
    scores, zeros = score_map(rows, floor, mode)
    events, ranks, ratios = defaultdict(dict), {}, {}
    meta = claim1.item_meta(data["items"], data["probe"])
    changes = {r["item_id"]: r["changed"]["slot"] for r in data["probe"] if r["hyp_key"] == "ctrl:contra"}
    variants = defaultdict(set)
    for u in data["units"]:
        variants[u["item_id"]].add(u["kind"])
    for item, m in meta.items():
        status = m["item"]["slot_status"]
        named = all(status[s] == "named" for s in m["constrained"])
        classes = claim1.posterior_classes(m)
        posts = {}
        for v in ("orig", *EDITS):
            if v != "orig" and v not in variants[item]:
                continue
            values = [scores.get((item, v, h)) for h in classes]
            if None in values:
                continue
            ranks[item, v] = values
            post, winners = posts[v] = posterior(values)
            events[f"post/{v}"][item,] = post
            events[f"post/{v}/{'named' if named else 'omitted'}"][item,] = post
            if v != "orig" and "orig" in posts:
                before, old = posts["orig"]
                events[f"change/{v}"][item,] = {
                    "first_flip": winners[0] != old[0], "disjoint": set(winners).isdisjoint(old),
                    "either_tied": max(len(winners), len(old)) > 1,
                    "abs_delta_p": abs(post["p_goal"] - before["p_goal"]),
                    "delta_log_q": post["log_q"] - before["log_q"]}
        for gold, other, family in claim1.bf_pairs(m):
            a, b = (scores.get((item, "orig", h)) for h in (gold, other))
            if None in (a, b):
                continue
            d, idx = a - b, (item, other)
            kind = family
            if family == "minus":
                slot = other.split(":")[1].split("|")[0]
                kind = status[slot]
                events[f"size/{kind}/{slot}"][idx] = {"mean_D": d, "median_D": d}
                events[f"size/{kind}"][idx] = {"median_D": d}
            if family == "contra":
                slot = changes[item]
                if status[slot] != "named":
                    raise ValueError(f"Unnamed contradiction {item}")
                for k in ("contra", f"contra/{slot}"):
                    events[k][idx] = {"win": d > 0, "tie": d == 0, "loss": d < 0, "mean_D": d, "median_D": d}
            ratios[idx] = (kind, d)
            for edit in sorted(variants[item]):
                c, e = (scores.get((item, edit, h)) for h in (gold, other))
                if None in (c, e):
                    continue
                after = c - e
                record = {"drift": abs(after - d), "sign_flip": d * after < 0}
                events[f"edit/{edit}"][idx] = record
                events[f"edit/{edit}/{family}"][idx] = record
    b2 = b2_events(data["neg"], scores, events, tolerance)
    return {"events": dict(events), "ranks": ranks, "ratios": ratios, "zero_vectors": sorted(zeros),
            "b2_check": b2}


def corpus(root, count):
    table = read_json(root / DERIVED_DIR / "reference_table.json")
    primary = table["variants"]["primary"]
    draws = read_json(root / DERIVED_DIR / "reference_replicates.json")["populations"]
    terms = reference.replicate_terms(draws, primary["a_from"], primary["b_from"], table["b_smoothing"])
    if len(terms) < count:
        raise ValueError("Too few corpus bootstrap replicates")
    return {"point": primary["slots"], "draws": terms[:count]}


def _np():
    import numpy as np
    return np


class Bootstrap(claim1.ItemBoot):
    """Row zero holds the estimate. Other rows share the same resampled item multiplicities."""

    def estimate(self, ids, values, middle=False):
        np = _np()
        if not values:
            return np.full(len(self.counts) + 1, np.nan)
        data = np.asarray(values, dtype=float)
        index = self._idx(ids)
        if middle:
            order = np.argsort(data)
            ordered = data[order]
            weights = self.counts[:, index[order]].astype(np.int32)
            total = np.cumsum(weights, axis=1, dtype=np.int32)
            n = total[:, -1:]
            # Average the two middle order statistics, even when a cluster occurs repeatedly.
            low = (total > (n - 1) // 2).argmax(axis=1)
            high = (total > n // 2).argmax(axis=1)
            reps = np.where(n[:, 0] > 0, (ordered[low] + ordered[high]) / 2, np.nan)
            return np.r_[np.median(data), reps]
        sums = np.bincount(index, weights=data, minlength=len(self.index))
        sizes = np.bincount(index, minlength=len(self.index))
        n = np.einsum("ij,j->i", self.counts, sizes)
        reps = np.einsum("ij,j->i", self.counts, sums) / np.maximum(1, n)
        return np.r_[data.mean(), np.where(n > 0, reps, np.nan)]


def public(series):
    np = _np()
    finite = series[1:][np.isfinite(series[1:])]
    return {"value": float(series[0]) if math.isfinite(series[0]) else None,
            "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
            "replicates": len(finite)}


def rate_bounds(left, right, universe, field):
    # Keep the known side even when the opposite prediction failed.
    if not universe:
        return None
    def bounds(rows):
        total = math.fsum(rows[k][field] for k in universe if k in rows)
        missing = len(universe) - len(rows.keys() & universe)
        return total / len(universe), (total + missing) / len(universe)
    lo, hi = bounds(left)
    if right is None:
        return [lo, hi]
    low, high = bounds(right)
    return [100 * (lo - high), 100 * (hi - low)]


def summarize(population, methods, boot, refs, *, compact=False):
    """Estimate one method or a pair, intersecting keys before every statistic and resample."""
    np = _np()
    ids = set(boot.items)
    paired = len(methods) == 2
    cells, raw, counts = {}, {}, {}

    def save(name, estimates, n, n_full, items, rate=False, bounds=None):
        row = {"n": n, "total": n_full, "items": items, "rate": rate, "coverage": n / n_full if n_full else None}
        if paired:
            row.update(left=public(estimates[0]), right=public(estimates[1]))
            diff = (estimates[0] - estimates[1]) * (100 if rate else 1)
            row.update(public(diff))
        else:
            row.update(public(estimates[0]))
        if bounds is not None:
            row["missing_bounds"] = bounds
        cells[name] = row
        raw[name] = estimates

    for section, possible in population["events"].items():
        if compact and section not in ("neg", "aff", "contra", "post/orig", "edit/typo1", "edit/para1") and not (
                section.startswith("size/") or section in [f"neg/{slot}" for slot in SLOTS]):
            continue
        universe = {k for k in possible if k[0] in ids}
        tables = [m["events"].get(section, {}) for m in methods]
        keys = sorted(universe.intersection(*(table.keys() for table in tables)))
        item_ids = [k[0] for k in keys]
        counts[section] = (len(keys), len(universe), len(set(item_ids)))
        for field in next(iter(possible.values())):
            name = f"{section}/{field}"
            if compact and name not in MAIN and field not in ("mean_D", "success"):
                continue
            values = [[t[k][field] for k in keys] for t in tables]
            estimates = [boot.estimate(item_ids, a, field in MEDIANS) for a in values]
            rate = field in RATES
            bounds = rate_bounds(tables[0], tables[1] if paired else None, universe, field) if rate else None
            save(name, estimates, *counts[section], rate, bounds)
            if rate and field != "top1":
                cells[name]["successes"] = [int(sum(a)) for a in values]
            if field == "drift" and not compact:
                grouped = defaultdict(list)
                for k in keys:
                    grouped[k[0]].append(k)
                samples = [boot.estimate(list(grouped), [median(t[k][field] for k in group)
                            for group in grouped.values()], True) for t in tables]
                save(f"{section}/item_drift", samples, len(grouped), len({k[0] for k in universe}), len(grouped))

    def pooled(names):
        return [np.mean(terms, axis=0) for terms in zip(*(raw[name] for name in names))]

    for task in ("neg", "aff"):
        names = [f"{task}/{slot}/success" for slot in SLOTS]
        if all(name in raw for name in names):
            save(f"{task}/macro", pooled(names), *counts[task], rate=True)
    gaps = []
    for direction in ("named", "omitted"):
        names, terms = [], []
        for slot in SLOTS:
            section = f"size/{direction}/{slot}"
            source = section + "/mean_D"
            if source not in raw:
                continue
            names.append(source)
            term = np.array([t[slot][direction] for t in [refs["point"], *refs["draws"][:len(boot.counts)]]], float)
            terms.append(term)
            signed = [values - term for values in raw[source]]
            save(section + "/gap", signed, *counts[section])
            cells[section + "/gap"]["reference"] = public(term)
            gaps.append(section + "/abs_gap")
            save(gaps[-1], [abs(s) for s in signed], *counts[section])
        if len(names) == 3:
            denom = np.mean(terms, axis=0)
            section = "size/" + direction
            n = sum(cells[name]["n"] for name in names)
            save(section + "/kept", [a / denom for a in pooled(names)], n, *counts[section][1:])
    if len(gaps) == 6:
        size_keys = {k[0] for k in population["ratios"] if k[0] in ids and k[1].startswith("minus:")
                     and all(k in m["ratios"] for m in methods)}
        save("size/abs_gap", pooled(gaps), sum(cells[k]["n"] for k in gaps), sum(cells[k]["total"] for k in gaps),
             len(size_keys))
    return cells


def reliability(obs, ids):
    out = {}
    for section, entries in obs["events"].items():
        if not section.startswith("post/"):
            continue
        bins = [[] for _ in range(5)]
        for (item,), r in entries.items():
            if item in ids:
                bins[min(4, int(5 * r["confidence"]))].append(r)
        out[section] = [{"n": len(b), "lower": k / 5, "upper": (k + 1) / 5,
                         "confidence": fmean(r["confidence"] for r in b) if b else None,
                         "accuracy": fmean(r["top1"] for r in b) if b else None} for k, b in enumerate(bins)]
    return out


def _sign(x):
    return int(x > 0) - int(x < 0)


def pair_diagnostics(left, right, boot):
    """Signs and winning sets compare identical tasks even if other answers are absent."""
    ids = set(boot.items)
    result = {"ranking": {}, "ratios": {}, "decisions": {}}
    for v in ("orig", *EDITS):
        keys = sorted(k for k in left["ranks"].keys() & right["ranks"].keys() if k[1] == v and k[0] in ids)
        corrs, equal, ties = [], [], [[], []]
        for k in keys:
            x, y = left["ranks"][k], right["ranks"][k]
            rho = claim1.spearman(x, y)
            if rho is not None:
                corrs.append((k[0], rho))
            for values, tie in zip((x, y), ties):
                tie.append(len(set(values)) < len(values))
            equal.append(posterior(x)[1] == posterior(y)[1])
        items = [k[0] for k in keys]
        result["ranking"][v] = {
            "n": len(keys), "undefined": len(keys) - len(corrs),
            "rho": public(boot.estimate([i for i, _ in corrs], [x for _, x in corrs], True)),
            "same_top": public(boot.estimate(items, equal)),
            "any_tie": [public(boot.estimate(items, t)) for t in ties]}
    for kind in ("all", "named", "omitted", "contra", "broad"):
        keys = sorted(k for k in left["ratios"].keys() & right["ratios"].keys()
                      if k[0] in ids and (kind == "all" or left["ratios"][k][0] == kind))
        pairs = [(left["ratios"][k][1], right["ratios"][k][1]) for k in keys]
        differences = [x - y for x, y in pairs]
        items = [k[0] for k in keys]
        table = [[0] * 3 for _ in range(3)]
        for x, y in pairs:
            table[_sign(x) + 1][_sign(y) + 1] += 1
        result["ratios"][kind] = {
            "n": len(keys), "signs_minus_zero_plus": table,
            "difference": public(boot.estimate(items, differences, True)),
            "abs_difference": public(boot.estimate(items, list(map(abs, differences)), True)),
            "within_factor_two": public(boot.estimate(items, [abs(d) <= math.log(2) for d in differences]))}
    for section in ("neg", "aff", "neg/neg1", "neg/neg2", *(f"neg/{s}" for s in SLOTS)):
        a, b = (m["events"].get(section, {}) for m in (left, right))
        keys = sorted(k for k in a.keys() & b.keys() if k[0] in ids)
        table = [[0, 0], [0, 0]]
        for k in keys:
            table[int(a[k]["success"])][int(b[k]["success"])] += 1
        result["decisions"][section] = {"n": len(keys), "failure_success": table}
    return result


def coherence(rows):
    """Deduplicate by UTF-8 only after selecting the common, fixed broad hypothesis."""
    broad = [r for r in rows if r["variant"] == "orig" and r["hyp_key"] == "broad|impl"]
    if len({r["h_sha256"] for r in broad}) != 1:
        raise ValueError("Broad goal changed")
    distinct, disagreements = {}, []
    for row in sorted(broad, key=lambda r: r["item_id"]):
        first = distinct.setdefault(row["u_sha256"], row)
        if (first.get("p"), first["score"]) != (row.get("p"), row["score"]):
            disagreements.append([first["item_id"], row["item_id"]])
    usable = [r for r in distinct.values() if r["score"] is not None]
    result = {"items": len(broad), "distinct": len(distinct), "usable": len(usable),
              "duplicate_disagreements": disagreements, "method": rows[0]["method"]}
    if rows[0]["method"] == "T":
        seqs = sorted(r["reply_ids"] for r in usable)
        if (any(not s for s in seqs) or any(a == b[:len(a)] for a, b in zip(seqs, seqs[1:]))
                or not all(r["boundary"] and r["ending"] in ("\n", "<|im_end|>") for r in usable)
                or len({r["prompt_sha256"] for r in broad}) != 1):
            raise ValueError("Cannot sum T without distinct terminated, prefix-free replies")
        result["prefix_free"] = True
        result["log_mass"] = logsumexp([r["score"] for r in usable]) if usable else None
        result["mass"] = math.exp(result["log_mass"]) if usable else None
    else:
        result["mass"] = math.fsum(r["p"] for r in usable) if usable else None
        if rows[0]["method"] == "E":
            result["violation"] = result["mass"] > 1 + 1e-6 if usable else None
    return result


def probability_scale(t, e):
    token = {(r["item_id"], r["hyp_key"]): r["score"] for r in t if r["variant"] == "orig"}
    rows = [(r.get("p"), token[r["item_id"], r["hyp_key"]]) for r in e if r["variant"] == "orig"]
    offsets = [math.log10(p) - s / math.log(10) for p, s in rows if p and s is not None]
    return {"n": len(offsets), "zeros": sum(p == 0 for p, _ in rows), "total": len(rows),
            "median_log10_E_minus_T": median(offsets) if offsets else None}


def historic_metrics(stats, history):
    names = {"top1": "post/orig/top1", "mean_log_p_goal": "post/orig/log_q", "contra_log_bf": "contra/mean_D",
             "negation_respected": "neg/success", "affirmation_respected": "aff/success", "cost:all": "size/named/median_D",
             **{f"flip:{e}": f"change/{e}/first_flip" for e in EDITS},
             **{f"cost:{s}": f"size/named/{s}/median_D" for s in SLOTS},
             **{f"negation:{s}": f"neg/{s}/success" for s in SLOTS}}
    result = {}
    for k, name in names.items():
        found = stats[name]
        tolerance = .01 if found["rate"] else .1
        diff = found["value"] - history[k] if found["value"] is not None else None
        result[k] = {"A5": history[k], "value": found["value"], "difference": diff, "n": found["n"],
                     "inspect": diff is None or abs(diff) > tolerance}
    return result


def evaluate(pop, obs, boot, refs, *, compact=False):
    results = {"available": {}, "paired": {}}
    for name, method in obs.items():
        results["available"][name] = summarize(pop, [method], boot, refs, compact=compact)
    for a, b in CONTRASTS:
        if a in obs and b in obs:
            results["paired"][f"{a}-{b}"] = summarize(pop, [obs[a], obs[b]], boot, refs, compact=compact)
    if not compact:
        results["comparisons"] = {f"{a}-{b}": pair_diagnostics(obs[a], obs[b], boot)
                                  for a, b in CONTRASTS if a in obs and b in obs}
        results["reliability"] = {name: reliability(method, set(boot.items)) for name, method in obs.items()}
    return results


def screen(stats, margins):
    """Apply the point-estimate screen to V minus T. Report interval overlap separately."""
    neg = stats["neg/success"]
    rules = {MAIN[0]: (1, 0), MAIN[1]: (1, 0), "neg/success": (-1, 0),
             "aff/success": (-1, 100 * margins["rate"]), "contra/win": (-1, 100 * margins["rate"]),
             "post/orig/top1": (-1, 100 * margins["rate"]), "post/orig/log_q": (-1, margins["log_q"]),
             "size/abs_gap": (1, margins["corpus"])}
    checks, uncertain, sensitive = {}, [], []
    for k, (direction, limit) in rules.items():
        stat = stats[k]
        if stat["value"] is None or stat["ci95"] is None:
            checks[k] = None
            continue
        checks[k] = direction * stat["value"] <= limit
        if k == "neg/success":
            checks[k] = neg["ci95"][0] > 0
        lo, hi = sorted(direction * x for x in stat["ci95"])
        if lo <= limit <= hi:
            uncertain.append(k)
        if stat.get("missing_bounds"):
            low, high = sorted(direction * x for x in stat["missing_bounds"])
            if low < limit <= high and stat["coverage"] < 1:
                sensitive.append(k)
    coverage = min(stats[k]["coverage"] or 0 for k in MAIN)
    return {"checks": checks, "minimum_coverage": coverage, "evidence_of_gain": checks["neg/success"],
            "uncertain_tradeoffs": uncertain, "missing_sensitive": sensitive,
            "status": ("inconclusive" if coverage < margins["coverage"] or sensitive or None in checks.values()
                       else "promising" if all(checks.values()) else "does not meet margins")}


def predictions(vt, exact):
    gains = {s: vt[f"neg/{s}/success"]["value"] for s in SLOTS}
    values = [gains[s] for s in SLOTS] + [vt[k]["value"] for k in (*MAIN[:3], "size/named/kept")]
    aff = vt["aff/success"]["left"]["value"]
    return {
        "P-V1": None if None in values[:3] or vt["neg/success"]["value"] is None else
                vt["neg/success"]["value"] > 0 and max(gains["food"], gains["area"]) == max(gains.values()),
        "P-V2": aff >= .98 if aff is not None else None,
        "P-V3": None if None in values[3:5] else all(x < 0 for x in values[3:5]),
        "P-V4": values[-1] < 0 if values[-1] is not None else None,
        "P-V5": exact["violation"] if exact and (exact["usable"] == exact["distinct"] or exact["violation"]) else None}


def zero_diagnostics(rows, verbal, token):
    """Descriptive decomposition of log loss. Never condition the main estimate on the answer."""
    posts = [x["events"].get("post/orig", {}) for x in (token, verbal)]
    gold = {(r["item_id"],): r.get("p") for r in rows
            if r["variant"] == "orig" and r["hyp_key"] == "G|impl"}
    usable = sorted(posts[0].keys() & posts[1].keys() & gold.keys())
    out = {}
    for tag, zero in (("gold_zero", True), ("gold_positive", False)):
        keys = [key for key in usable if gold[key] is not None and (gold[key] == 0) == zero]
        means = [fmean(post[k]["log_q"] for k in keys) if keys else None for post in posts]
        out[tag] = {"n": len(keys), "paired": len(usable), "token_log_q": means[0],
                    "verbal_log_q": means[1], "contribution_to_change":
                    (means[1] - means[0]) * len(keys) / len(usable) if keys else None}
    return out


def analyze(data, cells, cfg, refs):
    ids = [i["item_id"] for i in data["items"]]
    kept = [i["item_id"] for i in data["items"] if not i["mismatch"]]
    boot = Bootstrap(ids, cfg["replicates"], cfg["seed"])
    constant = observations(data, constant_rows(cells["T"]))
    obs = {m: observations(data, rows, floor=cfg["floor"], tolerance=cfg["tie_tolerance"])
           for m, rows in cells.items()}
    main = evaluate(constant, obs, boot, refs)
    main["constant"] = summarize(constant, [constant], boot, refs)
    main["uniform_prior"] = {k: v for k, v in main["constant"].items() if k.startswith("post/")}
    main["reliability"]["constant"] = reliability(constant, set(ids))
    main["zero_vectors"] = {m: len(o["zero_vectors"]) for m, o in obs.items()}
    main["zero_diagnostics"] = zero_diagnostics(cells["V"], obs["V"], obs["T"])
    main["coherence"] = {m: coherence(rows) for m, rows in cells.items()}
    main["scale"] = probability_scale(cells["T"], cells["E"]) if "E" in cells else None
    main["without_mismatch"] = evaluate(constant, obs, Bootstrap(kept, cfg["replicates"], cfg["seed"]), refs)
    main["screen"] = screen(main["paired"]["V-T"], cfg["margins"])
    main["sensitivity"] = {}
    for mode, floor in [("floor", f) for f in cfg["sensitivity_floors"]] + [
            ("positive", 0), ("exclude_zero", cfg["floor"])]:
        alt = {"T": obs["T"]}
        for m in ("V", "E"):
            if m not in cells:
                continue
            alt[m] = observations(data, cells[m], floor=floor, mode=mode, tolerance=cfg["tie_tolerance"])
        check = evaluate(constant, alt, boot, refs, compact=True)
        check["screen"] = screen(check["paired"]["V-T"], cfg["margins"])
        main["sensitivity"][str(floor) if mode == "floor" else mode] = check
    # Changing the numerical floor preserves coverage. Restricting to positive vectors may
    # instead remove every eligible unit, in which case there is no estimate to compare.
    def changed(label):
        alt = main["sensitivity"][label]["screen"]
        return (alt["status"], alt["evidence_of_gain"]) != (
            main["screen"]["status"], main["screen"]["evidence_of_gain"])

    main["screen"]["primary_floor_status"] = main["screen"]["status"]
    main["screen"]["floor_sensitive"] = any(changed(str(f)) for f in cfg["sensitivity_floors"])
    main["screen"]["zero_exclusion_sensitive"] = any(changed(label) for label in ("positive", "exclude_zero"))
    if main["screen"]["floor_sensitive"] or main["screen"]["zero_exclusion_sensitive"]:
        main["screen"]["status"] = "inconclusive"
    return main, obs


def control(data, left_rows, right_rows, pilot, cfg):
    """Descriptive comparison restricted to the same 24 items, with no optimism from resampling."""
    from robust_likelihood.multiwoz.verbalized import key

    items = set(pilot)
    left, right = [{key(r): r for r in rows if r["item_id"] in items} for rows in (left_rows, right_rows)]
    if left.keys() != right.keys():
        raise ValueError("Incomplete control")
    comparisons = []
    for k in left:
        x, y = left[k], right[k]
        if None not in (x["score"], y["score"]):
            comparisons.append((x["score"] - y["score"], x["p"] - y["p"] if "p" in x else None))
    a, b = (observations(data, list(rows.values())) for rows in (left, right))
    summary = pair_diagnostics(a, b, Bootstrap(pilot, 0, cfg["seed"]))
    dp = [p for _, p in comparisons if p is not None]
    summary.update(attempted=len(left), n=len(comparisons), items=len(items),
                   median_abs_log_change=median(abs(d) for d, _ in comparisons) if comparisons else None,
                   median_abs_p_change=median(map(abs, dp)) if dp else None,
                   p_changed=sum(d != 0 for d in dp) if dp else None,
                   mean_p_change=fmean(dp) if dp else None)
    return summary


def coverage(data, cells, obs, model):
    """Parsed rows and complete comparisons are counted separately. Slots identify B2 or the changed probe."""
    changes = {r["item_id"]: r["changed"]["slot"] for r in data["probe"] if r["hyp_key"] == "ctrl:contra"}
    rows = []
    for method, scores in cells.items():
        groups = defaultdict(list)
        for r in scores:
            h = r["hyp_key"]
            slot = r.get("slot") or (h.split(":")[1].split("|")[0] if h.startswith("minus:")
                                     else changes[r["item_id"]] if h == "ctrl:contra" else "shared")
            groups[r["group_type"], slot, r["variant"]].append(r)
        for (task, slot, variant), part in sorted(groups.items()):
            parsed = sum(r["score"] is not None for r in part)
            rows.append({"model": model, "method": method, "unit": "score", "task": task, "slot": slot,
                         "edit": variant, "attempted": len(part), "parsed": parsed, "excluded": len(part) - parsed,
                         "zeros": sum(r.get("p") == 0 for r in part), "ones": sum(r.get("p") == 1 for r in part),
                         "positive_floored": sum(0 < (r.get("p") or 0) < 1e-12 for r in part)})
    pop = observations(data, constant_rows(cells["T"]))
    for section, possible in sorted(pop["events"].items()):
        for method, method_obs in obs.items():
            mine = set(method_obs["events"].get(section, {}))
            for ref in [name for name in obs if name != method]:
                other = set(obs[ref]["events"].get(section, {}))
                rows.append({"model": model, "method": method, "unit": "comparison", "task": section,
                             "slot": next((s for s in SLOTS if s in section.split("/")), "all"),
                             "edit": next((s for s in (*EDITS, "neg1", "neg2", "affirm") if s in section.split("/")), "all"),
                             "attempted": len(possible), "usable": len(mine), "partner": ref,
                             "paired": len(mine & other), "excluded": len(possible) - len(mine & other)})
    return rows

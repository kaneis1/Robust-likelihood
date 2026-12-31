import math
from collections import defaultdict

import pytest

from robust_likelihood.multiwoz import verbalized as v, verbalized_analysis as a
from robust_likelihood.storage import repo_root


@pytest.fixture(scope="module")
def setup():
    manifest, data, groups = v.freeze(repo_root())
    rows = a.constant_rows([r for g in groups for r in g])
    return manifest, data, rows, a.observations(data, rows)


def test_constant_and_clustered_denominators(setup):
    pytest.importorskip("numpy")
    manifest, data, rows, constant = setup
    ids = [i["item_id"] for i in data["items"]]
    boot = a.Bootstrap(ids, 8, 20270104)
    refs = a.corpus(repo_root(), 8)
    stats = a.summarize(constant, [constant], boot, refs)
    for field in ("edit/typo1/drift", "edit/para1/drift", "neg/success", "aff/success", "contra/win",
                  "change/typo1/first_flip", "post/orig/brier"):
        assert stats[field]["value"] == (pytest.approx(1 - stats["post/orig/top1"]["value"]) if field.endswith("brier") else 0)
    assert [stats[k]["n"] for k in a.MAIN] == [1044, 1015, 544, 272, 581, 228, 235, 235]
    assert stats["post/orig/top_tie"]["value"] == stats["neg/tie"]["value"] == 1
    for (item, variant), values in constant["ranks"].items():
        assert constant["events"][f"post/{variant}"][item,]["top1"] == 1 / len(values)
    assert stats["size/named/kept"]["value"] == 0
    assert stats["size/abs_gap"]["ci95"][1] > stats["size/abs_gap"]["ci95"][0]
    assert sum(row["n"] for row in a.reliability(constant, set(ids))["post/orig"]) == 235
    subset = a.control(data, rows, rows, manifest["pilot"], manifest["config"])
    assert subset["n"] == 1236 and subset["ranking"]["orig"]["undefined"] == 24
    assert subset["decisions"]["neg"]["failure_success"] == [[50, 0], [0, 0]]


def test_gap_and_whole_unit_failures():
    units = [{"item_id": "i", "unit_id": "u", "slot": "food",
              "hypotheses": [{"key": k} for k in ("B", "X", "Y:1", "Y:2")]}]
    scores = {("u", variant, key): value if key == "X" else 0
              for variant, value in zip(("clean", "affirm", "neg1", "neg2"), (1, 3, .5, 1))
              for key in ("X", "Y:1", "Y:2")}
    events = defaultdict(dict)
    stats = a.b2_events(units, scores, events, 1e-6)
    assert stats["negation_respected"]["mean"] == stats["negation_tied"] == .5
    assert stats["affirmation_respected"]["mean"] == 1
    assert events["neg"]["i", "u", "neg1"]["success"]
    assert not events["neg"]["i", "u", "neg1"]["negative"]
    del scores["u", "neg2", "Y:2"]
    assert a.b2_events(units, scores, defaultdict(dict), 1e-6)["units"] == 0


def test_cluster_multiplicity_and_midpoint_median():
    np = pytest.importorskip("numpy")
    b = a.Bootstrap(["a", "b"], 2, 20270104)
    b.counts = np.array([[2, 0], [1, 1]])
    assert b.estimate(["a", "a", "b"], [2, 4, 100]).tolist() == pytest.approx([106/3, 3, 106/3])
    assert b.estimate(["a", "a", "b"], [2, 4, 100], True).tolist() == [4, 3, 4]
    assert a.rate_bounds({1: {"x": 1}}, {2: {"x": 0}}, {1, 2}, "x") == [0, 100]


def test_pair_intersection_invariance_and_zero_vectors(setup):
    pytest.importorskip("numpy")
    _, data, rows, pop = setup
    shifted = [{**r, "score": n % 5 + (20 if r["variant"] == "orig" else -2)} for n, r in enumerate(rows)]
    for r in shifted:
        del r["p"]
    ref = a.observations(data, shifted)
    newer = a.observations(data, [dict(r, score=r["score"] + 32) for r in shifted])
    for task, field in [("edit/typo1", "drift"), ("post/orig", "log_q"), ("neg", "delta")]:
        assert [r[field] for r in ref["events"][task].values()] == pytest.approx(
            [r[field] for r in newer["events"][task].values()])
    missing = a.observations(data, [dict(rows[0], score=None)] + rows[1:])
    stats = a.summarize(pop, [ref, missing], a.Bootstrap([i["item_id"] for i in data["items"]], 4, 20270104),
                        a.corpus(repo_root(), 4))
    assert stats["post/orig/top1"]["n"] == 234
    assert stats["edit/typo1/drift"]["n"] == 1039
    assert stats["neg/success"]["n"] == 544
    zeros = [dict(r, p=0) for r in rows[:7]]
    for mode, count in [("floor", 7), ("exclude_zero", 0), ("positive", 0)]:
        scores, failed = a.score_map(zeros, mode=mode)
        assert len(scores) == count and len(failed) == 1


def test_raw_sum_and_prefix_free():
    base = {"method": "E", "variant": "orig", "hyp_key": "broad|impl", "h_sha256": "same", "score": -1}
    e = [dict(base, item_id=i, u_sha256=u, p=p) for i, u, p in (("b", "one", .2), ("a", "one", .7), ("c", "two", .4))]
    check = a.coherence(e)
    assert check["distinct"] == 2 and check["violation"] and check["mass"] == pytest.approx(1.1)
    assert check["duplicate_disagreements"] == [["a", "b"]]
    t = [dict(r, method="T", boundary=True, ending="\n", prompt_sha256="same", reply_ids=[i, 99])
         for i, r in enumerate(e)]
    assert a.coherence(t)["mass"] == pytest.approx(2 * math.exp(-1))
    t[2]["reply_ids"] = [1, 99, 2, 99]
    with pytest.raises(ValueError, match="prefix-free"):
        a.coherence(t)


def test_zero_loss_decomposition_and_complete_bounds():
    rows = [{"variant": "orig", "hyp_key": "G|impl", "item_id": k, "p": p}
            for k, p in zip("abc", (0, .1, None))]

    def posts(a, b):
        return {"events": {"post/orig": {("a",): {"log_q": a}, ("b",): {"log_q": b}}}}

    split = a.zero_diagnostics(rows, posts(-20, -1), posts(-2, -3))
    assert split["gold_zero"]["paired"] == 2
    assert split["gold_zero"]["contribution_to_change"] == -9
    assert split["gold_positive"]["contribution_to_change"] == 1
    assert sum(x["contribution_to_change"] for x in split.values()) == -8
    tied = {i: {"top": 1/3} for i in range(106)}
    assert a.rate_bounds(tied, tied, set(tied), "top") == [0, 0]

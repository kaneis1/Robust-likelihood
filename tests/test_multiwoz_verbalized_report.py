"""End-to-end CPU fixture. Nothing is written to the project results directories."""

from collections import Counter
from types import SimpleNamespace

import pytest

from robust_likelihood.multiwoz import verbalized as v, verbalized_analysis as analysis, verbalized_report as report
from robust_likelihood.storage import read_json, read_jsonl, repo_root


class FakeScorer:
    def __init__(self, manifest, name):
        self.name, self.cfg, self.spec = name, manifest["config"], manifest["models"][name]

    def formatter(self, method):
        return SimpleNamespace(fmt="F" if method.endswith("plain") else self.spec["primary"])

    def render(self, group, method):
        return [self.formatter(method).fmt + r["H"] + ("" if method.startswith("T") else r["U"]) for r in group]

    def score(self, group, method, prompts):
        values = []
        for r in group:
            if method.startswith("T"):
                # Exact binary offsets keep zero-delta ties exact in the fixture.
                total = 1 + len(r["H"]) / 8 + len(r["U"]) / 16
                end = "\n" if self.formatter(method).fmt == "F" else "<|im_end|>"
                values.append({"valid": True, "boundary": True, "S": total, "score": -total, "error": None,
                               "ending": end, "length": 10, "tokens": 2, "floored": False,
                               "reply_ids": [int(r["u_sha256"][:12], 16), 99],
                               "trace": [{"id": 99, "logp": -total, "cumulative_S": total, "text": end}]})
            else:
                values.append(v.parse_answer("0" if r["hyp_key"] == "X" else "0.5", "end"))
        return values


def test_gated_report_and_figures(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    root = repo_root()
    frozen, data, _ = v.freeze(root)
    keep = {i["item_id"] for i in data["items"][:30]}
    data = {k: [r for r in rows if r["item_id"] in keep] if k in ("items", "units", "neg", "probe") else rows
            for k, rows in data.items()}
    groups = v.batches(data)
    subset = [i["item_id"] for i in data["items"][:4]]
    prompts = [v.digest("F" + r["H"] + r["U"]) for g in groups for r in g]
    manifest = dict(frozen, pilot=subset, config=dict(frozen["config"], replicates=4),
                    plain_prompts_sha256={"V": v.fingerprint(prompts)},
                    batches=dict(Counter(g[0]["group_type"] for g in groups)),
                    pilot_batches=dict(Counter(g[0]["group_type"] for g in groups if g[0]["item_id"] in subset)))
    monkeypatch.setattr(v, "prepare", lambda *a, **kw: (manifest, data, groups))
    monkeypatch.setattr(v, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(v, "REPORT", tmp_path / "docs")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2, 3))

    def load(m, name, prompts, demos):
        return FakeScorer(m, name), {"signature": name, "load_seconds": 1, "model": name, "frozen": v.fingerprint(m)}

    monkeypatch.setattr(v, "load_scorer", load)
    with pytest.raises(ValueError, match="STOP 2"):
        report.run_report(root, "test")
    for model in (v.BASE, v.INST):
        v.run_score(root, "test", model, "pilot")
    check = v.check_stage(root, "test", "pilot")
    assert check["passed"]
    for model in (v.BASE, v.INST):
        v.run_score(root, "test", model, "full", resume=True)
    assert v.check_stage(root, "test", "full")["passed"]
    result = report.run_report(root, "test")
    assert result["primary"]["value"] == 0
    assert result["predictions"]["P-V5"]
    full = read_json(v.REPORT / "metrics_v.json")
    assert len(full["controls"]) == 6
    assert full["models"][v.BASE]["sensitivity"]["positive"]["paired"]["V-T"]["neg/success"]["n"] == 0
    for stem in report.FIGURES:
        for ext in ("csv", "png", "pdf"):
            assert (v.REPORT / (stem + "." + ext)).stat().st_size > 100
    for path in ("summary.md", "examples.md", "manifest_v.json", "coverage.csv", "scorecard.csv"):
        assert (v.REPORT / path).stat().st_size > 100
    pilot = v.RESULTS_DIR / "test" / v.BASE / "pilot"
    rows = read_jsonl(pilot / "V.jsonl")
    for row in rows[:10]:
        row.update(v.parse_answer("unsure", "end"))
    v.write_jsonl(pilot / "V.jsonl", rows)
    meta = read_json(pilot / "V.json")
    v.write_json(pilot / "V.json", dict(meta, sha256=v.fingerprint(rows)))
    check = v.check_stage(root, "test", "pilot")
    assert not check["passed"]
    assert check["models"][v.BASE]["passed"] == {"T": True, "V": False, "E": True}
    assert check["models"][v.INST]["passed"]["V"]
    full = v.RESULTS_DIR / "test" / v.BASE / "full"
    rows = read_jsonl(full / "V.jsonl")
    rows[0]["prompt_sha256"] = "damaged"
    v.write_jsonl(full / "V.jsonl", rows)
    meta = read_json(full / "V.json")
    v.write_json(full / "V.json", dict(meta, sha256=v.fingerprint(rows),
                                      prompts_sha256=v.fingerprint([r["prompt_sha256"] for r in rows])))
    assert "Prompt hashes" in v.check_stage(root, "test", "full")["errors"][v.BASE]

"""python -m robust_likelihood.multiwoz download | prepare | run | analyze | lm-score | report

`run --label pilot` also writes pilot_report.md into the run folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from robust_likelihood.multiwoz import DERIVED_DIR, RAW_DIR, load_config
from robust_likelihood.multiwoz.corpus import (
    APPENDIX_A1,
    SLOTS,
    differences,
    item_population,
    load_goals,
    load_turns,
    pooled_population,
    select_items,
)
from robust_likelihood.keys import MissingAPIKey, UnrecognizedKeyLabels
from robust_likelihood.multiwoz.download import EXPECTED_DIALOGUES, ChecksumMismatch, download
from robust_likelihood.multiwoz.hypotheses import food_pool, value_pools
from robust_likelihood.multiwoz.jev_run import ModelIdChanged, run_jev
from robust_likelihood.multiwoz.metrics import analyze
from robust_likelihood.multiwoz.probe import APPENDIX_A4, build_probe, probe_summary
from robust_likelihood.multiwoz.reference import appendix_checks, build_reference, reference_markdown
from robust_likelihood.multiwoz.report import metrics_markdown, pilot_report, summary_markdown, write_figures
from robust_likelihood.planning import UnpinnedModelError
from robust_likelihood.storage import read_json, read_jsonl, repo_root, write_json, write_jsonl


def _write_compact(path: Path, payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare(root: Path, config: dict, raw: Path | None = None, derived: Path | None = None) -> dict:
    """Phases 2 to 4: select the analysis items, estimate the reference rates, and write the probe set."""
    if list(config["slots"]) != list(SLOTS):
        raise ValueError(f"configs/multiwoz_size_principle.json slots must be {list(SLOTS)}")
    raw = raw or root / RAW_DIR
    derived = derived or root / DERIVED_DIR
    goals = load_goals(raw)
    turns = load_turns(raw)
    items, selection = select_items(goals, turns, config["other_domains"])
    write_jsonl(derived / "items.jsonl", items)
    pooled, pooled_counts = pooled_population(goals, turns)
    populations = {
        "match_clean_turn0": item_population([item for item in items if item["set"] == "clean"]),
        "match_all_turn0": item_population(items),
        "pooled_first_restaurant_turn": pooled,
        "pooled_no_woz": [row for row in pooled if not row["dialogue_id"].startswith("WOZ")],
    }
    table, replicates = build_reference(populations, config)
    table["replicates_file"] = "reference_replicates.json"
    table["replicates_sha256"] = _write_compact(derived / "reference_replicates.json", replicates)
    table["selection"] = selection
    table["pooled_counts"] = pooled_counts
    pools = value_pools(food_pool(goals))
    probe = build_probe(items, pools)
    write_jsonl(derived / "probe.jsonl", probe)
    probe_counts = probe_summary(probe)
    probe_counts["food_pool_size"] = len(pools["food"])
    checks = {
        "A1": differences(APPENDIX_A1, selection),
        **appendix_checks(table),
        "A4": differences(APPENDIX_A4, probe_counts),
    }
    table["appendix_checks"] = checks
    write_json(derived / "reference_table.json", table)
    (derived / "reference_table.md").write_text(
        reference_markdown(table, selection, pooled_counts), encoding="utf-8", newline="\n"
    )
    return {
        "items": len(items),
        "selection": selection,
        "pooled_counts": pooled_counts,
        "primary_reference": table["variants"]["primary"],
        "probe": probe_counts,
        "appendix_differences": checks,
    }


def _result_runs(root: Path) -> list[Path]:
    """Every run folder of results/multiwoz, as the week-of-15-Dec commands discover their inputs."""
    from robust_likelihood.multiwoz import RESULTS_DIR

    return sorted(path.relative_to(root) for path in (root / RESULTS_DIR).iterdir() if path.is_dir())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robust_likelihood.multiwoz")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("prepare")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--wording", choices=["likely", "typical", "both"], default="both")
    run_parser.add_argument("--set", dest="set_name", choices=["clean", "fail_info", "all"], default="clean")
    run_parser.add_argument("--items", type=int, default=None)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument("--repeats", type=int, default=0)
    run_parser.add_argument("--max-requests", type=int, default=None)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--resume", default=None)
    run_parser.add_argument("--label", default="run")
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("run_dir")
    analyze_parser.add_argument("--repeats", default=None, help="folder of the repeat-check run")
    analyze_parser.add_argument("--lm", default=None, help="folder of the lm-score run")
    lm_parser = sub.add_parser("lm-score", help="Phase 8; needs the lm extra and a GPU")
    lm_parser.add_argument("--probe", default=str(DERIVED_DIR / "probe.jsonl"))
    lm_parser.add_argument("--model", default=None, help="defaults to the configured model")
    lm_parser.add_argument("--revision", default=None, help="Hugging Face revision; the hash used is recorded")
    lm_parser.add_argument("--samples", type=int, default=None, help="samples per hypothesis text")
    lm_parser.add_argument("--batch-size", type=int, default=16)
    lm_parser.add_argument("--limit-texts", type=int, default=None, help="smoke test on the first N texts")
    lm_parser.add_argument("--dtype", default="bfloat16")
    lm_parser.add_argument("--device", default=None, help="cuda, mps, or cpu; detected when omitted")
    lm_parser.add_argument("--label", default="lm")
    report_parser = sub.add_parser("report")
    report_parser.add_argument("run_dir")
    report_parser.add_argument("--lm", default=None, help="folder of the lm-score run")
    semantic_parser = sub.add_parser("semantic-check", help="claims plan 2a: regex slots against 2.2 turn 0")
    semantic_parser.add_argument("--out", default=str(Path("docs") / "claim1_results"))
    rewrites_parser = sub.add_parser("rewrites", help="claims plan 2b: rewrites through claude, checked by regex and NLI")
    rewrites_parser.add_argument("--pilot", type=int, default=None, help="seeded clean items; prints a cost estimate")
    rewrites_parser.add_argument("--workers", type=int, default=4)
    rewrites_parser.add_argument("--nli-device", default=None, help="cuda, mps, or cpu; detected when omitted")
    rewrites_parser.add_argument("--label", default=None)
    rewrites_parser.add_argument("--kind", default=None,
                                 help="only this kind (e.g. terse, docs/week_nov24_plan.md A2); its accepted rewrites "
                                      "go to derived/<kind>.jsonl")
    rewrites_parser.add_argument("--dry-run", action="store_true", help="count the units and calls; no API call")
    claim_parser = sub.add_parser("claim1-lm", help="claims plan 2c job A parts; needs the lm extra and a GPU")
    claim_parser.add_argument("--model", default="qwen", help="model key in configs/claims.json")
    claim_parser.add_argument("--parts", default="center,urewrite,hrewrite,hsample")
    claim_parser.add_argument("--phase8", required=True, help="folder of the Phase 8 lm-score run")
    claim_parser.add_argument("--batch-size", type=int, default=32)
    claim_parser.add_argument("--dtype", default="bfloat16")
    claim_parser.add_argument("--device", default=None)
    claim_parser.add_argument("--label", default=None)
    claim_parser.add_argument("--units-from", default=None,
                              help="score only the rewrites accepted by this rewrites-recheck run")
    audit_parser = sub.add_parser("rewrite-audit", help="export 100 accepted rewrites for human review")
    audit_parser.add_argument("run_dir")
    audit_parser.add_argument("--out", default=str(Path("docs") / "claim1_results" / "rewrite_audit.csv"))
    recheck_parser = sub.add_parser("rewrites-recheck",
                                    help="re-check a rewrite run's regex rejections with the current extractor")
    recheck_parser.add_argument("run_dir")
    recheck_parser.add_argument("--nli-device", default=None, help="cuda, mps, or cpu; detected when omitted")
    verbal_parser = sub.add_parser("verbalcheck", help="claims plan 2d job B: verbalized probabilities")
    verbal_parser.add_argument("runner", choices=["local", "api", "jev"])
    verbal_parser.add_argument("--phase8", default=None, help="folder of the Phase 8 lm-score run (local, api)")
    verbal_parser.add_argument("--model", default="qwen", help="local: model key in configs/claims.json")
    verbal_parser.add_argument("--dtype", default="bfloat16")
    verbal_parser.add_argument("--device", default=None)
    verbal_parser.add_argument("--limit", type=int, default=None, help="local: smoke test on the first N queries")
    verbal_parser.add_argument("--providers", default="claude,gpt", help="api: comma-separated")
    verbal_parser.add_argument("--pilot", type=int, default=None, help="api: seeded queries per provider")
    verbal_parser.add_argument("--workers", type=int, default=4)
    verbal_parser.add_argument("--wording", choices=["likely", "typical", "both"], default="both", help="jev")
    verbal_parser.add_argument("--max-requests", type=int, default=None)
    verbal_parser.add_argument("--dry-run", action="store_true", help="api, jev: plan and print, no calls")
    verbal_parser.add_argument("--resume", default=None, help="local, jev: run folder to continue")
    verbal_parser.add_argument("--label", default=None)
    analysis_parser = sub.add_parser("claim1", help="claims plan 2e: claim 1 and claim 2 analysis and report")
    analysis_parser.add_argument("--phase8", required=True, help="folder of the Phase 8 lm-score run")
    analysis_parser.add_argument("--lm", nargs="+", required=True, help="claim1-lm run folders (job A, job B recheck)")
    analysis_parser.add_argument("--verbal", nargs="+", required=True, help="verbalcheck local and api run folders")
    analysis_parser.add_argument("--jev-full", required=True, help="the full Jev run on the original probe")
    analysis_parser.add_argument("--jev", default=None, help="the Jev run on the rewrites")
    analysis_parser.add_argument("--out", default=str(Path("docs") / "claim1_results"))
    analysis_parser.add_argument("--no-figures", action="store_true")
    typ_parser = sub.add_parser("typv0", help="claims plan step 3: typicality v0 from the saved samples")
    typ_parser.add_argument("--phase8", required=True, help="folder of the Phase 8 lm-score run")
    typ_parser.add_argument("--lm", nargs="+", required=True, help="Qwen claim1-lm run folders (center, rewrites)")
    typ_parser.add_argument("--verbal", nargs="+", required=True, help="verbalcheck local and api run folders")
    typ_parser.add_argument("--jev-full", required=True, help="the full Jev run on the original probe")
    typ_parser.add_argument("--claim1", default=str(Path("docs") / "claim1_results" / "metrics.json"))
    typ_parser.add_argument("--out", default=str(Path("docs") / "typicality_v0_results"))
    fewshot_parser = sub.add_parser("sim-fewshot", help="simulator study: the 8 few-shot examples of format F (raw corpus)")
    fewshot_parser.add_argument("--raw", default=str(RAW_DIR))
    check_parser = sub.add_parser("sim-check", help="simulator study Phase 1: format check; needs a GPU")
    check_parser.add_argument("--models", default=None, help="comma-separated keys of configs/simulator.json")
    check_parser.add_argument("--all", action="store_true", help="every model and format in the config")
    check_parser.add_argument("--phase8", required=True, help="folder of the Phase 8 lm-score run (for P0)")
    check_parser.add_argument("--dtype", default="bfloat16")
    check_parser.add_argument("--device", default=None)
    check_parser.add_argument("--batch-size", type=int, default=16)
    score_parser = sub.add_parser("sim-score", help="simulator study Phase 2: one model and format; needs a GPU")
    score_parser.add_argument("--model", required=True, help="a key of configs/simulator.json")
    score_parser.add_argument("--format", required=True, dest="fmt", help="S, B, N, or F")
    score_parser.add_argument("--parts", default=None,
                              help="comma-separated of samples,human,urewrite,hrewrite,hsample, or the week-of-24-Nov "
                                   "parts uperturb,xscore, or the week-of-15-Dec parts refscore,negscore "
                                   "(default: all the Phase 2 plan runs for the model)")
    score_parser.add_argument("--samples-dir", default=None, help="xscore: the model's Phase 2 run (its samples)")
    score_parser.add_argument("--first-items", type=int, default=None,
                              help="smoke run: only the first N clean items (sorted ids)")
    score_parser.add_argument("--hsample-limit", type=int, default=None, help="smoke run: only the first N hsample units")
    score_parser.add_argument("--include-fail", action="store_true", help="also score the fail_info probe rows")
    score_parser.add_argument("--dtype", default="bfloat16")
    score_parser.add_argument("--device", default=None)
    score_parser.add_argument("--batch-size", type=int, default=32)
    score_parser.add_argument("--label", default=None)
    score_parser.add_argument("--refs", default=None,
                              help="refscore, negscore: comma-separated reference texts to score, e.g. all (Part F); "
                                   "default: every text of week_dec15.references")
    for command, text in (("typ-quantile", "week of 24 Nov Part C: quantile-bin typicality from saved samples"),
                          ("wk-analyze", "week of 24 Nov Parts A-C: metrics from the uperturb, hsample, Phase 2 runs")):
        week_parser = sub.add_parser(command, help=text)
        week_parser.add_argument("--runs", nargs="+", required=True, help="sim-score and sim-week run folders")
        week_parser.add_argument("--out", default="docs/week_nov24_results")
    student_parser = sub.add_parser("student-train", help="week of 24 Nov Part D: train one student; needs a GPU")
    student_parser.add_argument("--run", required=True, choices=["R-lin", "R-mlp", "C-mlp"])
    student_parser.add_argument("--scheme", required=True, choices=["cent1B:6bins", "cent1Q"],
                                help="the bin scheme frozen at STOP 3")
    student_parser.add_argument("--phase2", required=True, help="qwen3_base's Phase 2 run (samples, human scores)")
    student_parser.add_argument("--xscore", required=True, help="the sim-week run with xscore.jsonl")
    student_parser.add_argument("--device", default=None)
    student_parser.add_argument("--limit", type=int, default=None, help="smoke run: only the first N training pairs")
    student_parser.add_argument("--eval-every", type=int, default=None)
    student_parser.add_argument("--ref", default="broad", choices=["none", "broad", "chat", "all"],
                                help="week of 15 Dec C2: the teacher's reference (default: last week's broad)")
    student_parser.add_argument("--aug", default="off", choices=["off", "on"], help="week of 15 Dec C2: augmentation")
    student_parser.add_argument("--seed", type=int, default=None, help="training seed (default 20261124)")
    student_parser.add_argument("--refscore", default=None,
                                help="--ref chat or all: qwen3_base's sim-dec refscore run (default: the newest finished "
                                     "full one that scored the reference)")
    student_parser.add_argument("--domains", default=None,
                                help="week of 15 Dec D2: comma-separated of restaurant, mdkg, vh (default restaurant)")
    student_parser.add_argument("--clips-samples", default=None,
                                help="a CLIPS domain: the clips hsample run (default: the newest in results/clips)")
    student_parser.add_argument("--clips-xscore", default=None,
                                help="a CLIPS domain: the clips xscore run (default: the newest in results/clips)")
    predict_parser = sub.add_parser("student-predict",
                                    help="week of 15 Dec B2: a trained student's predictions on the negation set; GPU")
    predict_parser.add_argument("--runs", nargs="+", required=True, help="student run folders with checkpoint.pt")
    predict_parser.add_argument("--device", default=None)
    student_eval_parser = sub.add_parser("student-eval", help="week of 24 Nov Part D: metrics from the student runs")
    student_eval_parser.add_argument("--runs", nargs="+", required=True, help="student run folders")
    student_eval_parser.add_argument("--phase2", nargs="+", required=True,
                                     help="sim-score and sim-week run folders (teacher, baselines)")
    student_eval_parser.add_argument("--jev", default=None, help="the Jev full run (scores.jsonl)")
    student_eval_parser.add_argument("--out", default="docs/week_nov24_results")
    student_eval_parser.add_argument("--negation", default=None,
                                     help="week of 15 Dec C3: the B2 units file; adds negation and Part A metrics")
    student_eval_parser.add_argument("--name", default="metrics_d", help="output file name, without .json")
    dec_out = str(Path("docs") / "week_dec15_results")
    binning_parser = sub.add_parser("dec-binning", help="week of 15 Dec A1: bin-width sweep on the teacher's scores")
    binning_parser.add_argument("--runs", nargs="*", default=None,
                                help="sim-score and sim-week run folders (default: every folder of results/multiwoz)")
    binning_parser.add_argument("--out", default=dec_out)
    binning_parser.add_argument("--ref", default=None, help="Part F: another reference, e.g. all (default: broad, cent1B)")
    binning_parser.add_argument("--name", default=None,
                                help="output file name, without .json (default: metrics_a1; metrics_f3_binning under --ref all)")
    outliers_parser = sub.add_parser("dec-outliers", help="week of 15 Dec A2: the students' 50 worst pairs, tagged")
    outliers_parser.add_argument("--runs", nargs="+", required=True, help="the student run folders")
    outliers_parser.add_argument("--phase2", nargs="*", default=None,
                                 help="sim-score run folders (default: every folder of results/multiwoz)")
    outliers_parser.add_argument("--out", default=dec_out)
    outliers_parser.add_argument("--name", default="metrics_a2", help="output file name, without .json (Part F: metrics_f4_outliers)")
    neg_parser = sub.add_parser("neg-build", help="week of 15 Dec B2: the negation units (raw corpus for the food pool)")
    neg_parser.add_argument("--raw", default=str(RAW_DIR))
    all_parser = sub.add_parser("ref-all-build", help="week of 15 Dec F1: the all reference text (raw corpus for the food pool)")
    all_parser.add_argument("--raw", default=str(RAW_DIR))
    refs_parser = sub.add_parser("dec-refs", help="week of 15 Dec B3: the references compared, and the negation set")
    refs_parser.add_argument("--runs", nargs="*", default=None,
                             help="sim-score, sim-week and sim-dec run folders (default: every folder of results/multiwoz)")
    refs_parser.add_argument("--students", nargs="*", default=[], help="student run folders (negation predictions)")
    refs_parser.add_argument("--out", default=dec_out)
    refs_parser.add_argument("--refs", default=None,
                             help="comma-separated references to compare (default: every one with scores); Part F adds all")
    refs_parser.add_argument("--name", default="metrics_b", help="output file name, without .json (Part F: metrics_f3)")
    grid_parser = sub.add_parser("dec-grid", help="week of 15 Dec C3: the R-mlp grid from student-eval --negation")
    grid_parser.add_argument("--metrics", nargs="+", default=[str(Path("docs") / "week_dec15_results" / "metrics_c3.json")],
                             help="student-eval outputs, read together (Part F: metrics_c3.json metrics_f4.json)")
    grid_parser.add_argument("--out", default=dec_out)
    part_f_parser = sub.add_parser("part-f", help="week of 15 Dec Part F: F2, the predictions and part_f.md (CPU)")
    part_f_parser.add_argument("--runs", nargs="*", default=None,
                               help="sim-score, sim-week and sim-dec run folders (default: every folder of results/multiwoz)")
    part_f_parser.add_argument("--out", default=dec_out)
    dec_report_parser = sub.add_parser("dec-report", help="week of 15 Dec: summary.md, five figures and the scorecard")
    dec_report_parser.add_argument("--out", default=dec_out)
    dec_report_parser.add_argument("--no-figures", action="store_true")
    aug_parser = sub.add_parser("aug-build", help="week of 15 Dec C1: count the training variants (CPU)")
    aug_parser.add_argument("--phase2", default=None, help="qwen3_base's Phase 2 run (default: found in results/multiwoz)")
    aug_parser.add_argument("--out", default=dec_out)
    para_parser = sub.add_parser("aug-para", help="week of 15 Dec C1: paraphrase the training samples; needs a GPU")
    para_parser.add_argument("--model", required=True, help="the paraphraser, a key of configs/simulator.json")
    para_parser.add_argument("--phase2", default=None, help="qwen3_base's Phase 2 run (default: found in results/multiwoz)")
    para_parser.add_argument("--batch-size", type=int, default=128)
    para_parser.add_argument("--limit", type=int, default=None, help="smoke run: only the first N samples")
    para_parser.add_argument("--dtype", default="bfloat16")
    para_parser.add_argument("--device", default=None)
    jan_out = str(Path("docs") / "week_jan04_results")
    domain_build_parser = sub.add_parser("domain-build", help="week of 4 Jan A1-A4, A6: items, hypotheses, few-shot "
                                         "examples and units of the new domains (raw corpus; CPU)")
    domain_build_parser.add_argument("--domains", default="restaurant,hotel,train,taxi")
    domain_para_parser = sub.add_parser("domain-para", help="week of 4 Jan A5: para1 of the new domains' turns; needs a GPU")
    domain_para_parser.add_argument("--model", default="qwen25_inst", help="the paraphraser (C1's)")
    domain_para_parser.add_argument("--domains", default="hotel,train,taxi")
    domain_para_parser.add_argument("--batch-size", type=int, default=128)
    domain_para_parser.add_argument("--first-items", type=int, default=None, help="smoke run: the first N items per domain")
    domain_para_parser.add_argument("--dtype", default="bfloat16")
    domain_para_parser.add_argument("--device", default=None)
    domain_score_parser = sub.add_parser("domain-score", help="week of 4 Jan A5: the human turns and negation units of "
                                         "every domain, format F; needs a GPU")
    domain_score_parser.add_argument("--model", default="qwen3_base,qwen3_06_base", help="comma-separated model keys")
    domain_score_parser.add_argument("--domains", default="restaurant,hotel,train,taxi")
    domain_score_parser.add_argument("--first-items", type=int, default=None, help="smoke run: the first N items per domain")
    domain_score_parser.add_argument("--dtype", default="bfloat16")
    domain_score_parser.add_argument("--device", default=None)
    domain_report_parser = sub.add_parser("domain-report", help="week of 4 Jan A5: the table for STOP 2 (CPU)")
    domain_report_parser.add_argument("--runs", nargs="+", required=True, help="domain-score run folders, one per model")
    domain_report_parser.add_argument("--out", default=jan_out)
    domain_report_parser.add_argument("--no-figures", action="store_true")
    wk_report_parser = sub.add_parser("wk-report", help="week of 24 Nov: summary.md and figures")
    wk_report_parser.add_argument("--out", default="docs/week_nov24_results")
    wk_report_parser.add_argument("--no-figures", action="store_true")
    analyze_parser = sub.add_parser("sim-analyze", help="simulator study Phase 3: metrics from the sim-score runs")
    analyze_parser.add_argument("--runs", nargs="*", default=[], help="sim-score run folders (others are skipped)")
    analyze_parser.add_argument("--phase8", default=None, help="the Phase 8 run, analyzed as qwen25_inst|P0")
    analyze_parser.add_argument("--p0-lm", nargs="*", default=[], help="claims job A Qwen folders (center, rewrites)")
    analyze_parser.add_argument("--raw", default=str(RAW_DIR))
    analyze_parser.add_argument("--labels", default=None, help="comma-separated model|format labels to keep")
    analyze_parser.add_argument("--out", default=str(Path("docs") / "simulator_results"))
    report_parser = sub.add_parser("sim-report", help="simulator study Phase 4: summary.md and figures")
    report_parser.add_argument("--out", default=str(Path("docs") / "simulator_results"))
    report_parser.add_argument("--no-figures", action="store_true")
    pilot_plan_parser = sub.add_parser("sim-pilot-plan",
                                       help="simulator study Phase 5: the pilot dialogues and histories (raw corpus)")
    pilot_plan_parser.add_argument("--raw", default=str(RAW_DIR))
    pilot_parser = sub.add_parser("sim-pilot", help="simulator study Phase 5: one model, turns 2-3; needs a GPU")
    pilot_parser.add_argument("--model", required=True, help="a key of configs/simulator.json phase5.models")
    pilot_parser.add_argument("--format", default=None, dest="fmt", help="default: phase5.format (S)")
    pilot_parser.add_argument("--dtype", default="bfloat16")
    pilot_parser.add_argument("--device", default=None)
    pilot_parser.add_argument("--batch-size", type=int, default=32)
    pilot_parser.add_argument("--label", default=None)
    pilot_analyze_parser = sub.add_parser("sim-pilot-analyze", help="simulator study Phase 5: coverage by turn")
    pilot_analyze_parser.add_argument("--runs", nargs="*", default=[],
                                      help="sim-pilot and sim-score run folders (others are skipped)")
    pilot_analyze_parser.add_argument("--out", default=str(Path("docs") / "simulator_results" / "pilot"))
    pilot_analyze_parser.add_argument("--no-figures", action="store_true")
    noise_parser = sub.add_parser("sim-noise", help="simulator study: null urewrite rescoring (noise floor); needs a GPU")
    noise_parser.add_argument("--runs", required=True, help="comma-separated model:format, e.g. osim_mid:S,userlm:S")
    noise_parser.add_argument("--dtype", default="bfloat16")
    noise_parser.add_argument("--device", default=None)
    noise_analyze_parser = sub.add_parser("sim-noise-analyze", help="simulator study: noise floor against real shifts")
    noise_analyze_parser.add_argument("--runs", nargs="*", default=[], help="sim-noise and sim-score run folders")
    noise_analyze_parser.add_argument("--out", default=str(Path("docs") / "simulator_results"))
    for name in ("v-prepare", "v-check", "v-score", "v-report"):
        part_v = sub.add_parser(name, help="Part V restaurant comparison")
        part_v.add_argument("--run", required=True)
        if name in ("v-check", "v-score"):
            part_v.add_argument("--stage", choices=("pilot", "full"), required=name == "v-score")
        if name == "v-score":
            part_v.add_argument("--model", choices=("qwen3_base", "qwen3_inst"), required=True)
            part_v.add_argument("--resume", action="store_true")
        if name == "v-report":
            part_v.add_argument("--prepared-only", action="store_true", help="CPU validation before inference")
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except (
        ChecksumMismatch,
        ModelIdChanged,
        MissingAPIKey,
        UnrecognizedKeyLabels,
        UnpinnedModelError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _dispatch(args) -> int:
    root = repo_root()
    if args.command in ("v-prepare", "v-check", "v-score", "v-report"):
        from robust_likelihood.multiwoz import verbalized

        if args.command == "v-report":
            from robust_likelihood.multiwoz.verbalized_report import run_report

            result = run_report(root, args.run, prepared=args.prepared_only)
        elif args.command == "v-score":
            result = verbalized.run_score(root, args.run, args.model, args.stage, resume=args.resume)
        elif args.command == "v-check" and args.stage:
            result = verbalized.check_stage(root, args.run, args.stage)
        else:
            result = verbalized.run_prepare(root, args.run, check=args.command == "v-check")
        print(json.dumps(result, indent=2))
        return 0 if result.get("passed", True) else 1
    config = load_config(root)
    if args.command == "download":
        summary = download(root, config)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if summary["dialogues"] != EXPECTED_DIALOGUES:
            print(f"Dialogue counts differ from Appendix A: expected {EXPECTED_DIALOGUES}", file=sys.stderr)
            return 1
        return 0
    if args.command == "prepare":
        summary = prepare(root, config)
        print(json.dumps(summary, indent=2, sort_keys=True))
        failed = False
        for table, problems in summary["appendix_differences"].items():
            if problems:
                failed = True
                print(f"Appendix {table} differs; stop and ask:", file=sys.stderr)
                for problem in problems:
                    print(f"  {problem}", file=sys.stderr)
            else:
                print(f"Appendix {table} matches.")
        return 1 if failed else 0
    if args.command == "run":
        summary = run_jev(
            root,
            config,
            wording=args.wording,
            set_name=args.set_name,
            items=args.items,
            seed=args.seed,
            repeats=args.repeats,
            max_requests=args.max_requests,
            dry_run=args.dry_run,
            resume=None if args.resume is None else Path(args.resume),
            label=args.label,
        )
        if summary["dry_run"]:
            return 0
        run_dir = Path(summary["run_dir"])
        if read_json(run_dir / "manifest.json")["label"] == "pilot":
            report = run_dir / "pilot_report.md"
            report.write_text(pilot_report(run_dir, root / DERIVED_DIR), encoding="utf-8", newline="\n")
            summary["pilot_report"] = str(report)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "analyze":
        run_dir = Path(args.run_dir)
        metrics = analyze(
            run_dir,
            root / DERIVED_DIR,
            config,
            repeats_dir=None if args.repeats is None else Path(args.repeats),
            lm_dir=None if args.lm is None else Path(args.lm),
        )
        write_json(run_dir / "metrics.json", metrics)
        (run_dir / "metrics.md").write_text(metrics_markdown(metrics), encoding="utf-8", newline="\n")
        for row in metrics["predictions"]:
            result = row.get("status", "pending") if row["pass"] is None else ("pass" if row["pass"] else "fail")
            print(f"{row['id']}: {result}  value={row.get('value')}")
        print(f"Wrote {run_dir / 'metrics.json'} and {run_dir / 'metrics.md'}")
        return 0
    if args.command == "lm-score":
        from robust_likelihood.multiwoz.lm import lm_score

        summary = lm_score(
            root,
            config,
            Path(args.probe),
            model_name=args.model,
            revision=args.revision,
            samples=args.samples,
            batch_size=args.batch_size,
            limit_texts=args.limit_texts,
            label=args.label,
            dtype=args.dtype,
            device=args.device,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "report":
        run_dir = Path(args.run_dir)
        lm_dir = None if args.lm is None else Path(args.lm)
        metrics = read_json(run_dir / "metrics.json")
        figures = write_figures(run_dir, root / DERIVED_DIR, metrics, lm_dir)
        summary = summary_markdown(
            metrics,
            read_json(root / DERIVED_DIR / "reference_table.json"),
            read_json(run_dir / "manifest.json"),
            config["multiwoz"]["commit"],
            None if lm_dir is None else read_json(lm_dir / "manifest.json"),
        )
        (run_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
        print(f"Wrote {run_dir / 'summary.md'} and {len(figures)} figure files")
        return 0
    if args.command == "semantic-check":
        from robust_likelihood.multiwoz.semantic import (
            VOCAB_FILE,
            build_vocab,
            check_markdown,
            hypothesis_check,
            semantic_check,
        )

        vocab = build_vocab(root / RAW_DIR)
        write_json(root / DERIVED_DIR / VOCAB_FILE, vocab)
        result = semantic_check(read_jsonl(root / DERIVED_DIR / "items.jsonl"), vocab)
        result["hypotheses"] = hypothesis_check(read_jsonl(root / DERIVED_DIR / "probe.jsonl"), vocab)
        print(f"hypothesis texts: {100 * result['hypotheses']['agreement']:.1f}% extract exactly")
        out = root / args.out
        write_json(out / "semantic_check.json", result)
        (out / "semantic_check.md").write_text(check_markdown(result), encoding="utf-8", newline="\n")
        for slot, rate in result["agreement"].items():
            print(f"{slot}: {100 * rate:.1f}% agreement")
        print(f"Wrote {out / 'semantic_check.md'}")
        if not result["passes_95"]:
            print("Agreement is below 95% on some slot; stop and ask.", file=sys.stderr)
            return 1
        return 0
    if args.command == "rewrites":
        from robust_likelihood.multiwoz.rewrites import (
            cost_estimate,
            full_llm_units,
            planned_units,
            run_rewrites,
            write_derived,
            write_extra,
        )

        kinds = (args.kind,) if args.kind else None
        if args.dry_run:
            print(json.dumps(planned_units(root / DERIVED_DIR, kinds or ()), indent=2))
            return 0
        summary = run_rewrites(root, pilot=args.pilot, workers=args.workers, nli_device=args.nli_device,
                               label=args.label, kinds=kinds)
        if args.kind and not args.pilot:
            summary["derived"] = write_extra(Path(summary["run_dir"]), root / DERIVED_DIR, args.kind)
        elif args.pilot:
            price = read_json(root / "configs" / "dice.json")["api_prices_usd_per_mtok"]["claude"]
            summary["full_run_estimate"] = cost_estimate(summary, full_llm_units(root / DERIVED_DIR), price)
        else:
            items = [item for item in read_jsonl(root / DERIVED_DIR / "items.jsonl") if item["set"] == "clean"]
            summary["derived"] = write_derived(Path(summary["run_dir"]), root / DERIVED_DIR, items)
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "claim1-lm":
        from robust_likelihood.multiwoz.claim1_lm import claim1_lm

        units = None
        if args.units_from is not None:
            units = {row["unit_id"] for row in read_jsonl(Path(args.units_from) / "accepted.jsonl")}
        summary = claim1_lm(root, args.model, args.parts.split(","), Path(args.phase8), batch_size=args.batch_size,
                            dtype=args.dtype, device=args.device, label=args.label, units=units)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "rewrite-audit":
        from robust_likelihood.multiwoz.report import write_csv
        from robust_likelihood.multiwoz.rewrites import acceptance_markdown, audit_rows

        accepted = read_jsonl(Path(args.run_dir) / "accepted.jsonl")
        rows = audit_rows(accepted)
        write_csv(root / args.out, rows)
        (root / args.out).with_name("rewrite_acceptance.md").write_text(
            acceptance_markdown(read_json(Path(args.run_dir) / "manifest.json"), accepted), encoding="utf-8",
            newline="\n")
        print(f"Wrote {len(rows)} rows to {root / args.out}; mark meaning_preserved y or n, then stop for review.")
        return 0
    if args.command == "rewrites-recheck":
        from robust_likelihood.multiwoz.rewrites import recheck_run, write_derived

        run_dir = Path(args.run_dir)
        summary = recheck_run(root, run_dir, nli_device=args.nli_device)
        items = [item for item in read_jsonl(root / DERIVED_DIR / "items.jsonl") if item["set"] == "clean"]
        summary["derived"] = write_derived(run_dir, root / DERIVED_DIR, items, extra_runs=(Path(summary["run_dir"]),))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "claim1":
        from robust_likelihood.multiwoz.claim1 import run_claim1

        summary = run_claim1(root, phase8=Path(args.phase8), lm_runs=[Path(path) for path in args.lm],
                             verbal=[Path(path) for path in args.verbal], jev_full=Path(args.jev_full),
                             jev=None if args.jev is None else Path(args.jev), out=root / args.out,
                             figures=not args.no_figures)
        for row in summary["predictions"]:
            result = row.get("status", "pending") if row["pass"] is None else ("pass" if row["pass"] else "fail")
            print(f"{row['id']}: {result}  value={row.get('value')}")
        print(json.dumps({key: summary[key] for key in ("out", "figures", "pending", "elapsed_seconds")}, indent=2))
        return 0
    if args.command == "typv0":
        from robust_likelihood.multiwoz.typv0 import run_typv0

        summary = run_typv0(root, phase8=Path(args.phase8), lm_runs=[Path(path) for path in args.lm],
                            verbal=[Path(path) for path in args.verbal], jev_full=Path(args.jev_full),
                            claim1_metrics=root / args.claim1, out=root / args.out)
        for row in summary["predictions"]:
            print(f"{row['id']}: {'pass' if row['pass'] else 'fail'}  value={row['value']}")
        print(json.dumps({key: summary[key] for key in ("out", "elapsed_seconds")}, indent=2))
        return 0
    if args.command == "verbalcheck":
        from robust_likelihood.multiwoz import verbalcheck

        phase8 = None if args.phase8 is None else Path(args.phase8)
        if args.runner in ("local", "api") and phase8 is None:
            raise ValueError("--phase8 is needed: the normalization queries use its samples")
        if args.runner == "local":
            summary = verbalcheck.run_local(root, args.model, phase8, dtype=args.dtype, device=args.device,
                                            limit=args.limit, label=args.label,
                                            resume=None if args.resume is None else Path(args.resume))
        elif args.runner == "api":
            summary = verbalcheck.run_api(root, args.providers.split(","), phase8, pilot=args.pilot,
                                          workers=args.workers, max_requests=args.max_requests,
                                          dry_run=args.dry_run, label=args.label)
        else:
            summary = verbalcheck.run_jev_rewrites(root, config, wording=args.wording, max_requests=args.max_requests,
                                                   dry_run=args.dry_run,
                                                   resume=None if args.resume is None else Path(args.resume))
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "sim-fewshot":
        from robust_likelihood.multiwoz.sim import write_fewshot

        print(json.dumps(write_fewshot(root, root / args.raw), indent=2))
        return 0
    if args.command == "sim-check":
        from robust_likelihood.multiwoz.sim import format_check

        if not args.all and not args.models:
            raise ValueError("name --models or pass --all")
        keys = None if args.all else args.models.split(",")
        summary = format_check(root, keys, Path(args.phase8), dtype=args.dtype, device=args.device,
                               batch_size=args.batch_size)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "sim-score":
        from robust_likelihood.multiwoz.sim_score import sim_score

        items = None
        if args.first_items:
            clean = sorted(item["item_id"] for item in read_jsonl(root / DERIVED_DIR / "items.jsonl")
                           if item["set"] == "clean")
            items = set(clean[:args.first_items])
        summary = sim_score(root, args.model, args.fmt, parts=args.parts.split(",") if args.parts else None,
                            include_fail=True if args.include_fail else None, batch_size=args.batch_size,
                            dtype=args.dtype, device=args.device, label=args.label, items=items,
                            samples_dir=Path(args.samples_dir) if args.samples_dir else None,
                            hsample_limit=args.hsample_limit, refs=args.refs.split(",") if args.refs else None)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command in ("typ-quantile", "wk-analyze"):
        from robust_likelihood.multiwoz.wk_analyze import run_wk_analyze

        summary = run_wk_analyze(root, runs=[Path(path) for path in args.runs], out=root / args.out,
                                 parts=("c",) if args.command == "typ-quantile" else ("a", "b", "c"))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if args.command == "student-train":
        from robust_likelihood.multiwoz.wk_student import student_train

        domains = args.domains.split(",") if args.domains else None
        clips_samples = Path(args.clips_samples) if args.clips_samples else None
        clips_xscore = Path(args.clips_xscore) if args.clips_xscore else None
        if domains and set(domains) - {"restaurant"}:
            from robust_likelihood.clips.dec_domains import newest

            clips_samples = clips_samples or newest(root, "hsample")
            clips_xscore = clips_xscore or newest(root, "xscore")
        refscore = Path(args.refscore) if args.refscore else None
        if refscore is None and args.ref in ("chat", "all"):
            from robust_likelihood.multiwoz.dec_refs import dec_ref_runs

            refscore = dec_ref_runs(_result_runs(root)).get("qwen3_base|F", {}).get("refscore", {}).get(args.ref)
            if refscore is None:
                raise SystemExit(f"--ref {args.ref}: no finished refscore run of qwen3_base|F scored it; pass --refscore")
            print(f"refscore run for {args.ref}: {refscore}")
        summary = student_train(root, args.run, scheme_choice=args.scheme, phase2=Path(args.phase2),
                                xscore_dir=Path(args.xscore), device=args.device, limit=args.limit,
                                settings={"eval_every": args.eval_every} if args.eval_every else None,
                                ref=args.ref, aug=args.aug, seed=args.seed,
                                refscore=refscore,
                                domains=domains, clips_samples=clips_samples, clips_xscore=clips_xscore)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "student-predict":
        from robust_likelihood.multiwoz.dec_student import student_predict

        print(json.dumps([student_predict(root, Path(path), device=args.device) for path in args.runs], indent=2))
        return 0
    if args.command == "student-eval":
        from robust_likelihood.multiwoz.wk_student_eval import run_student_eval

        summary = run_student_eval(root, runs=[Path(path) for path in args.runs],
                                   phase2=[Path(path) for path in args.phase2],
                                   jev=Path(args.jev) if args.jev else None, out=root / args.out,
                                   negation=root / args.negation if args.negation else None, name=args.name)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if args.command == "dec-binning":
        from robust_likelihood.multiwoz.dec_binning import run_dec_binning

        runs = [Path(path) for path in args.runs] if args.runs else _result_runs(root)
        name = args.name or ("metrics_a1" if args.ref in (None, "broad") else f"metrics_f3_binning_{args.ref}"
                             if args.ref != "all" else "metrics_f3_binning")
        print(json.dumps(run_dec_binning(root, runs=runs, out=root / args.out, ref=args.ref, name=name),
                         indent=2, ensure_ascii=False))
        return 0
    if args.command == "dec-outliers":
        from robust_likelihood.multiwoz.dec_outliers import run_dec_outliers_cli

        runs = [Path(path) for path in args.phase2] if args.phase2 else _result_runs(root)
        print(json.dumps(run_dec_outliers_cli(root, students=[Path(path) for path in args.runs], runs=runs,
                                              out=root / args.out, name=args.name), indent=2, ensure_ascii=False))
        return 0
    if args.command == "ref-all-build":
        from robust_likelihood.multiwoz.dec_all import run_ref_all_build

        print(json.dumps(run_ref_all_build(root, raw=root / args.raw), indent=2))
        return 0
    if args.command == "neg-build":
        from robust_likelihood.multiwoz.dec_negation import run_neg_build

        print(json.dumps(run_neg_build(root, raw=root / args.raw), indent=2))
        return 0
    if args.command == "dec-refs":
        from robust_likelihood.multiwoz.dec_refs import run_dec_refs

        runs = [Path(path) for path in args.runs] if args.runs else _result_runs(root)
        print(json.dumps(run_dec_refs(root, runs=runs, students=[Path(path) for path in args.students],
                                      out=root / args.out, refs=args.refs.split(",") if args.refs else None,
                                      name=args.name), indent=2, ensure_ascii=False))
        return 0
    if args.command == "dec-grid":
        from robust_likelihood.multiwoz.dec_grid import run_dec_grid

        print(json.dumps(run_dec_grid(root, metrics=[root / path for path in args.metrics], out=root / args.out), indent=2))
        return 0
    if args.command == "part-f":
        from robust_likelihood.multiwoz.dec_all import run_part_f

        runs = [Path(path) for path in args.runs] if args.runs else _result_runs(root)
        print(json.dumps(run_part_f(root, runs=runs, out=root / args.out), indent=2, ensure_ascii=False))
        return 0
    if args.command == "dec-report":
        from robust_likelihood.multiwoz.dec_report import run_dec_report

        print(json.dumps(run_dec_report(root, root / args.out, figures=not args.no_figures), indent=2))
        return 0
    if args.command in ("aug-build", "aug-para"):
        from robust_likelihood.multiwoz.sim_analyze import discover

        phase2 = Path(args.phase2) if args.phase2 else discover(_result_runs(root))["qwen3_base|F"]
        if args.command == "aug-build":
            from robust_likelihood.multiwoz.dec_augment import run_aug_build

            print(json.dumps(run_aug_build(root, phase2=phase2, out=root / args.out), indent=2, ensure_ascii=False))
            return 0
        from robust_likelihood.multiwoz.dec_augment import run_aug_para

        print(json.dumps(run_aug_para(root, model_key=args.model, phase2=phase2, batch_size=args.batch_size,
                                      limit=args.limit, dtype=args.dtype, device=args.device), indent=2))
        return 0
    if args.command == "domain-build":
        from robust_likelihood.multiwoz.domain_build import run_domain_build

        print(json.dumps(run_domain_build(root, args.domains.split(",")), indent=2, ensure_ascii=False))
        return 0
    if args.command == "domain-para":
        from robust_likelihood.multiwoz.domain_score import run_domain_para

        print(json.dumps(run_domain_para(root, model_key=args.model, domains=args.domains.split(","),
                                         batch_size=args.batch_size, first_items=args.first_items, dtype=args.dtype,
                                         device=args.device), indent=2, ensure_ascii=False))
        return 0
    if args.command == "domain-score":
        from robust_likelihood.multiwoz.domain_score import run_domain_score

        print(json.dumps(run_domain_score(root, model_keys=args.model.split(","), domains=args.domains.split(","),
                                          first_items=args.first_items, dtype=args.dtype, device=args.device), indent=2))
        return 0
    if args.command == "domain-report":
        from robust_likelihood.multiwoz.domain_report import run_domain_report

        print(json.dumps(run_domain_report(root, runs=[root / path for path in args.runs], out=root / args.out,
                                           figure=not args.no_figures), indent=2))
        return 0
    if args.command == "wk-report":
        from robust_likelihood.multiwoz.wk_report import run_wk_report

        print(json.dumps(run_wk_report(root, root / args.out, figures=not args.no_figures), indent=2))
        return 0
    if args.command == "sim-analyze":
        from robust_likelihood.multiwoz.sim_analyze import run_sim_analyze

        summary = run_sim_analyze(root, runs=[Path(path) for path in args.runs],
                                  phase8=Path(args.phase8) if args.phase8 else None,
                                  p0_lm=[Path(path) for path in args.p0_lm], raw=root / args.raw, out=root / args.out,
                                  labels=args.labels.split(",") if args.labels else None)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if args.command == "sim-report":
        from robust_likelihood.multiwoz.sim_report import run_sim_report

        print(json.dumps(run_sim_report(root, root / args.out, figures=not args.no_figures), indent=2))
        return 0
    if args.command == "sim-pilot-plan":
        from robust_likelihood.multiwoz.sim_pilot import write_pilot_plan

        print(json.dumps(write_pilot_plan(root, root / args.raw), indent=2))
        return 0
    if args.command == "sim-pilot":
        from robust_likelihood.multiwoz.sim_pilot import sim_pilot

        summary = sim_pilot(root, args.model, args.fmt, batch_size=args.batch_size, dtype=args.dtype,
                            device=args.device, label=args.label)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "sim-pilot-analyze":
        from robust_likelihood.multiwoz.sim_pilot_report import run_pilot_analyze

        summary = run_pilot_analyze(root, runs=[Path(path) for path in args.runs], out=root / args.out,
                                    figures=not args.no_figures)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if args.command == "sim-noise":
        from robust_likelihood.multiwoz.sim_noise import sim_noise_many

        summary = sim_noise_many(root, args.runs.split(","), dtype=args.dtype, device=args.device)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "sim-noise-analyze":
        from robust_likelihood.multiwoz.sim_noise import run_noise_analyze

        print(json.dumps(run_noise_analyze(root, runs=[Path(path) for path in args.runs], out=root / args.out), indent=2))
        return 0
    raise ValueError(f"Unknown command {args.command}")


if __name__ == "__main__":
    sys.exit(main())

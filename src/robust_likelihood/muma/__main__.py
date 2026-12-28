"""python -m robust_likelihood.muma <command>; docs/week_jan04_plan.md, Part G."""

from __future__ import annotations

import argparse
import json
import sys

from robust_likelihood.storage import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robust_likelihood.muma")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="G1: fetch MuMA-ToM's text files at the pinned commit (no videos)")
    sub.add_parser("prepare", help="G1: the 150 language conversations and the frozen split, without answers")
    world_parser = sub.add_parser("world-check", help="G2: check the world-state labels and export 30 for a hand check")
    world_parser.add_argument("--out", default="docs/week_jan04_results")
    sub.add_parser("key", help="G1-G2: join the answer key (after the labels are committed); the labels' ceiling")
    score_parser = sub.add_parser("score", help="G3-G4 (GPU): every reply under the six hypotheses, per scorer")
    score_parser.add_argument("--scorers", default="all", help="comma-separated keys of configs/muma.json scorers, or all")
    score_parser.add_argument("--student", default="config", help="a student run folder name, config, or none")
    score_parser.add_argument("--limit", type=int, default=None, help="smoke run: the first N conversations")
    score_parser.add_argument("--device", default=None)
    report_parser = sub.add_parser("report", help="G5-G6: metrics per scorer, the gate and the predictions")
    report_parser.add_argument("--runs", required=True, help="comma-separated score run folders; a later one wins for a scorer; folder@tag[=a+b] keeps a run's scorers as scorer@tag")
    report_parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    report_parser.add_argument("--out", default=None, help="write the metrics JSON (and a .md beside it)")
    report_parser.add_argument("--figure", default=None, help="a folder for figure 1 (.png, .pdf, .csv)")
    args = parser.parse_args(argv)
    root = repo_root()
    if args.command == "download":
        from robust_likelihood.muma.download import download

        result = download(root)
    elif args.command == "prepare":
        from robust_likelihood.muma.prepare import run_prepare

        result = run_prepare(root)
    elif args.command == "world-check":
        from pathlib import Path

        from robust_likelihood.muma.world import run_world_check

        result = run_world_check(root, root / Path(args.out))
    elif args.command == "key":
        from robust_likelihood.muma.key import run_key

        result = run_key(root)
    elif args.command == "score":
        from robust_likelihood.muma.score import load_config, run_score

        config = load_config(root)
        scorers = list(config["scorers"]) if args.scorers == "all" else [key for key in args.scorers.split(",") if key]
        student = {"config": config["student_run"], "none": None}.get(args.student, args.student)
        result = run_score(root, scorers, student=student, device=args.device, limit=args.limit)
    elif args.command == "report":
        from pathlib import Path

        from robust_likelihood.muma.report import figure_gate, markdown, run_report

        out = root / Path(args.out) if args.out else None
        from robust_likelihood.muma.report import parse_run

        runs = [(root / Path(folder), tag, only) for folder, tag, only in map(parse_run, filter(None, args.runs.split(",")))]
        result = run_report(root, runs, split=args.split, out=out)
        if out is not None:
            out.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
        if args.figure:
            figure_gate(result, root / Path(args.figure))
        print(markdown(result))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

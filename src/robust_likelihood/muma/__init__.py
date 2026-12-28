"""MuMA-ToM's language conversations as a theory-of-mind gate (week of 4 Jan, Part G; docs/week_jan04_plan.md).

Only the 150 conversations with quoted speech are used. Each has the asker's question and the speaker's
reply; the question is whether the reply helps or hinders, given what the speaker knows (W).
"""

from __future__ import annotations

from pathlib import Path

CONFIG_FILE = Path("configs") / "muma.json"
RAW_DIR = Path("data") / "muma" / "raw"
DERIVED_DIR = Path("data") / "muma" / "derived"
CHECKSUM_FILE = Path("data") / "muma" / "checksum.json"
RESULTS_DIR = Path("results") / "muma"

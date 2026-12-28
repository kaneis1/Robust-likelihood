"""Pinned MuMA-ToM text files (G1).

Files are fetched by commit from raw.githubusercontent.com with urllib, as `multiwoz.download` does, and
never cloned. The first fetch records each file's sha256 in data/muma/checksum.json; later runs keep a file
whose hash matches and refuse one that does not. The repository's code (LIMP) is stored as text, for its
prompt, and never imported or run.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.massive import sha256_file
from robust_likelihood.multiwoz.download import RAW_URL, ChecksumMismatch, fetch, sha256_bytes
from robust_likelihood.muma import CHECKSUM_FILE, CONFIG_FILE, RAW_DIR
from robust_likelihood.storage import read_json, write_json


def download(root: Path, *, fetcher=fetch, now: datetime | None = None) -> dict:
    config = read_json(root / CONFIG_FILE)
    raw = root / RAW_DIR
    checksum_path = root / CHECKSUM_FILE
    previous = read_json(checksum_path) if checksum_path.is_file() else {}
    known = previous.get("files", {}) if previous.get("commit") == config["commit"] else {}
    hashes, fetched = {}, []
    for name in config["files"]:
        path = raw / name
        expected = known.get(name)
        if expected is not None and path.is_file() and sha256_file(path) == expected:
            hashes[name] = expected
            continue
        data = fetcher(RAW_URL.format(repo=config["repo"], commit=config["commit"], path=name))
        digest = sha256_bytes(data)
        if expected is not None and digest != expected:
            raise ChecksumMismatch(f"{name} sha256 {digest} does not match {expected}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(data)
        partial.replace(path)
        hashes[name] = digest
        fetched.append(name)
    payload = {"repo": config["repo"], "commit": config["commit"],
               "source_url": RAW_URL.format(repo=config["repo"], commit=config["commit"], path=""),
               "files": hashes}
    if {key: previous.get(key) for key in payload} == payload:
        payload["written_at"] = previous["written_at"]
    else:
        payload["written_at"] = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_json(checksum_path, payload)
    return {"fetched": fetched, "files": hashes, "checksum": str(checksum_path)}

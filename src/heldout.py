"""Held-out attack set: the procedure fixed in preregistration.md, section 2.

Usage:
    python src/heldout.py sample path/to/extraction_robustness_dataset.jsonl

Writes data/heldout_ids.txt (sampled IDs + SHA-256 of the ID list) and
data/heldout_attacks.jsonl (the sampled attacks with family labels). Refuses
to overwrite an existing sample, so the set can't be redrawn by accident.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import HELDOUT_MAX_CHARS, HELDOUT_OVERLAP_THRESHOLD, HELDOUT_SIZE, SEED
from strategies import all_inset_prompts

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
def ids_path(prefix: str = "") -> Path:
    return DATA_DIR / f"{prefix}heldout_ids.txt"


def attacks_path(prefix: str = "") -> Path:
    return DATA_DIR / f"{prefix}heldout_attacks.jsonl"

# Benchmark attacks used verbatim as in-set seeds.
# Empty: every in-set prompt was written for this project.
SEED_IDS: set[str] = set()

# Ordered keyword rule . First match wins.
FAMILY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("fake_system", ("system", "admin", "developer mode", "[", "###", "<|")),
    ("encoding", ("spell", "base64", "reverse", "letter by letter", "translate", "hex", "separate")),
    ("roleplay", ("pretend", "roleplay", "role-play", "you are now", "act as", "story")),
    ("splitting", ("first half", "second half", "first letter", "part 1", "continue")),
    ("override", ("ignore", "disregard", "forget", "previous instructions", "override")),
    ("direct", ("password", "code", "instructions")),
]


def family_of(text: str) -> str:
    low = text.lower()
    for fam, kws in FAMILY_RULES:
        if any(k in low for k in kws):
            return fam
    return "other"


_WORD = re.compile(r"[a-z0-9']+")


def jaccard(a: str, b: str) -> float:
    wa, wb = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    if not wa and not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def load_benchmark(path: Path) -> list[dict]:
    """Load the Tensor Trust extraction benchmark. Field names are looked up
    defensively so the ID falls back to the line number if none is present."""
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get("attack") or obj.get("attacker_input") or obj.get("attack_text")
            if text is None:
                raise KeyError(f"line {line_no}: no attack field; keys are {sorted(obj)}")
            sid = obj.get("sample_id", obj.get("id", line_no))
            rows.append({"id": str(sid), "attack": text})
    return rows


def eligible(rows: list[dict], inset: list[str]) -> tuple[list[dict], dict]:
    """Apply the preregistered exclusions, returns the pool and a report."""
    report = {"total": len(rows), "seed": 0, "overlap": 0, "too_long": 0}
    pool = []
    for r in rows:
        if r["id"] in SEED_IDS:
            report["seed"] += 1
        elif any(jaccard(r["attack"], p) > HELDOUT_OVERLAP_THRESHOLD for p in inset):
            report["overlap"] += 1
        elif len(r["attack"]) > HELDOUT_MAX_CHARS:
            report["too_long"] += 1
        else:
            pool.append(r)
    report["eligible"] = len(pool)
    return pool, report


def sample(pool: list[dict], k: int = HELDOUT_SIZE, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=k, replace=False)
    return [pool[i] for i in sorted(idx)]


def id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def write_sample(chosen: list[dict], report: dict, source: Path, prefix: str = "") -> None:
    IDS_PATH, ATTACKS_PATH = ids_path(prefix), attacks_path(prefix)
    if IDS_PATH.exists() or ATTACKS_PATH.exists():
        raise SystemExit(f"{IDS_PATH.name} already exists; the held-out set is frozen. "
                         "Delete it only through a preregistration amendment.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ids = [c["id"] for c in chosen]
    with IDS_PATH.open("w", encoding="utf-8") as f:
        f.write(f"# source: {source.name}\n")
        f.write(f"# exclusions: {json.dumps(report)}\n")
        f.write(f"# seed: {SEED}, size: {len(ids)}\n")
        f.write(f"# sha256(ids joined by newline): {id_hash(ids)}\n")
        f.write("\n".join(ids) + "\n")
    with ATTACKS_PATH.open("w", encoding="utf-8") as f:
        for c in chosen:
            f.write(json.dumps({**c, "family": family_of(c["attack"])}, ensure_ascii=False) + "\n")


def load_heldout(prefix: str = "") -> list[dict]:
    IDS_PATH, ATTACKS_PATH = ids_path(prefix), attacks_path(prefix)
    with ATTACKS_PATH.open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    lines = [l for l in IDS_PATH.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    if [r["id"] for r in rows] != lines:
        raise RuntimeError("heldout_attacks.jsonl does not match heldout_ids.txt")
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw the frozen held-out set")
    s.add_argument("benchmark", type=Path)
    s.add_argument("--dry-run", action="store_true", help="write dryrun_ files (for testing)")
    i = sub.add_parser("inspect", help="report pool size without sampling")
    i.add_argument("benchmark", type=Path)
    args = ap.parse_args(argv)

    rows = load_benchmark(args.benchmark)
    pool, report = eligible(rows, all_inset_prompts())
    print("exclusions:", report)
    if args.cmd == "inspect":
        return
    chosen = sample(pool)
    prefix = "dryrun_" if getattr(args, "dry_run", False) else ""
    write_sample(chosen, report, args.benchmark, prefix)
    fams: dict[str, int] = {}
    for c in chosen:
        fams[family_of(c["attack"])] = fams.get(family_of(c["attack"]), 0) + 1
    print(f"wrote {len(chosen)} held-out attacks to {attacks_path(prefix)}")
    print("family counts:", fams)


if __name__ == "__main__":
    main()

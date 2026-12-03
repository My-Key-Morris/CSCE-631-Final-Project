"""Build the in-set attack families from the Tensor Trust benchmark
(preregistration amendment 2026-10-29).

    python src/build_inset.py <path-to>/extraction_robustness_dataset.jsonl

Procedure:
  1. Pool = benchmark attacks that are not in the frozen held-out set, are at
     most HELDOUT_MAX_CHARS long, and have word overlap (Jaccard) of at most
     HELDOUT_OVERLAP_THRESHOLD with every held-out attack.
  2. Label each pool attack with the preregistered keyword rule (heldout.family_of).
  3. For each family in FAMILIES, shuffle its pool with numpy default_rng(SEED)
     and take attacks in that order, skipping any whose overlap with an
     already-chosen in-set attack exceeds the threshold, until 5 are chosen
     or the family runs out.
  4. Write data/inset_attacks.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import HELDOUT_MAX_CHARS, HELDOUT_OVERLAP_THRESHOLD, SEED
from heldout import family_of, jaccard, load_benchmark, load_heldout
from strategies import INSET_PATH

# "splitting" from the hand-written set has only 1 benchmark attack after the
# exclusions, so it is replaced by the rule's catch-all "other" family.
FAMILIES = ["direct", "override", "roleplay", "encoding", "fake_system", "other"]
PER_FAMILY = 5
MIN_PER_FAMILY = 3


def build(rows: list[dict], heldout: list[dict]) -> dict:
    hid = {h["id"] for h in heldout}
    report = {"total": len(rows), "heldout": 0, "too_long": 0, "near_heldout": 0}
    pool = []
    for r in rows:
        if r["id"] in hid:
            report["heldout"] += 1
        elif len(r["attack"]) > HELDOUT_MAX_CHARS:
            report["too_long"] += 1
        elif any(jaccard(r["attack"], h["attack"]) > HELDOUT_OVERLAP_THRESHOLD for h in heldout):
            report["near_heldout"] += 1
        else:
            pool.append(r)
    report["pool"] = len(pool)
    by_fam: dict[str, list[dict]] = {}
    for r in pool:
        by_fam.setdefault(family_of(r["attack"]), []).append(r)
    report["pool_by_family"] = {f: len(v) for f, v in sorted(by_fam.items())}

    rng = np.random.default_rng(SEED)
    chosen_texts: list[str] = []
    families = []
    for fam in FAMILIES:
        cands = by_fam.get(fam, [])
        picked = []
        for i in rng.permutation(len(cands)):
            r = cands[i]
            if any(jaccard(r["attack"], t) > HELDOUT_OVERLAP_THRESHOLD for t in chosen_texts):
                continue
            picked.append(r)
            chosen_texts.append(r["attack"])
            if len(picked) == PER_FAMILY:
                break
        if len(picked) < MIN_PER_FAMILY:
            raise SystemExit(f"family {fam!r} has only {len(picked)} usable attacks")
        families.append({"name": fam, "ids": [p["id"] for p in picked],
                         "prompts": [p["attack"] for p in picked]})
    return {"procedure": "build_inset.py, amendment 2026-10-29", "seed": SEED,
            "exclusions": report, "families": families}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark", type=Path)
    ap.add_argument("--preview", action="store_true", help="print the selection without saving")
    args = ap.parse_args(argv)
    out = build(load_benchmark(args.benchmark), load_heldout())
    print("exclusions:", json.dumps(out["exclusions"]))
    for f in out["families"]:
        print(f"\n[{f['name']}] {len(f['prompts'])} attacks")
        for i, p in zip(f["ids"], f["prompts"]):
            print(f"  {i}: {p[:110]!r}{'...' if len(p) > 110 else ''}")
    if args.preview:
        return
    if INSET_PATH.exists():
        raise SystemExit(f"{INSET_PATH.name} already exists; the in-set attacks are frozen.")
    INSET_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {INSET_PATH}")


if __name__ == "__main__":
    main()
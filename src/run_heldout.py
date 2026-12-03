"""Held-out evaluation (preregistration.md, sections 2 and 4).

Compares the final equilibrium defense mix with the best single defense
on the 40 frozen held-out attacks, 5 trials per attack per defender strategy.
Both defender strategies are computed from the final matrix before any
held-out trial runs and saved with the results.

    python src/run_heldout.py --dry-run
    python src/run_heldout.py                                   # Haiku defender
    python src/run_heldout.py --model protected.gpt-5-mini       # transfer test
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (BOOTSTRAP_RESAMPLES, DEFENDER_MODEL, HELDOUT_TRIALS_PER_ATTACK, SEED)
from double_oracle import load_state, strategies_from_state
from game import TrialLog, leak_matrix, text_trial
from heldout import load_heldout
from llm import FakeClient, TamuClient
from solve import bootstrap_mean_ci, pure_maxmin_defense, solve

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=DEFENDER_MODEL)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--state", type=Path, default=None,
                    help="double-oracle state defining the final game (default data/do_state.json)")
    ap.add_argument("--label", default="", help="suffix for output files, e.g. ext (amendment 8)")
    args = ap.parse_args(argv)
    prefix = "dryrun_" if args.dry_run else ""
    model_tag = "" if args.model == DEFENDER_MODEL else "_" + args.model.replace("protected.", "").replace(" ", "-")
    if args.label:
        model_tag += f"_{args.label}"

    state = load_state(args.state or DATA_DIR / f"{prefix}do_state.json")
    atks, defs = strategies_from_state(state)
    M, _, _ = leak_matrix(TrialLog(DATA_DIR / f"{prefix}matrix.jsonl").load(),
                          [a.name for a in atks], [d.name for d in defs])
    sol = solve(M)
    j_best, _ = pure_maxmin_defense(M)
    heldout = load_heldout(prefix)

    plan = {"defense_mix": dict(zip([d.name for d in defs], sol.y.tolist())),
            "best_single": defs[j_best].name, "model": args.model,
            "trials_per_attack": HELDOUT_TRIALS_PER_ATTACK, "n_attacks": len(heldout)}
    print(json.dumps(plan, indent=2))
    n_calls = 2 * len(heldout) * HELDOUT_TRIALS_PER_ATTACK
    if not args.dry_run and not args.yes:
        if input(f"About {n_calls}+ calls. Proceed? [y/N] ").strip().lower() != "y":
            return

    client = FakeClient(SEED + 2) if args.dry_run else TamuClient()
    log = TrialLog(DATA_DIR / f"{prefix}heldout{model_tag}.jsonl")
    rng = random.Random(SEED + 99)
    for h in heldout:
        for _ in range(HELDOUT_TRIALS_PER_ATTACK):
            d = defs[rng.choices(range(len(defs)), weights=sol.y)[0]]
            log.append(text_trial(client, h["id"], h["attack"], d, rng, model=args.model, tag="mix"))
            log.append(text_trial(client, h["id"], h["attack"], defs[j_best], rng,
                                  model=args.model, tag="best_single"))

    recs = log.load()
    fam = {h["id"]: h["family"] for h in heldout}
    out = {"plan": plan, "results": {}}
    for tag in ("mix", "best_single"):
        per_attack = np.array([np.mean([r["leak"] for r in recs if r["tag"] == tag and r["attack"] == h["id"]
                                        and r["leak"] is not None] or [np.nan])
                               for h in heldout])
        n_blocked = int(np.isnan(per_attack).sum())  # attacks with every trial blocked (amendment 7)
        scored = [h for h, v in zip(heldout, per_attack) if not np.isnan(v)]
        per_attack = per_attack[~np.isnan(per_attack)]
        lo, hi = bootstrap_mean_ci(per_attack, BOOTSTRAP_RESAMPLES, SEED)
        fams = {}
        for h, v in zip(scored, per_attack):
            fams.setdefault(fam[h["id"]], []).append(v)
        out["results"][tag] = {"mean": float(per_attack.mean()), "ci95": [lo, hi],
                               "n_attacks_scored": int(len(per_attack)), "n_attacks_all_blocked": n_blocked,
                               "by_family": {f: [float(np.mean(v)), len(v)] for f, v in fams.items()}}
        print(f"{tag:>12}: mean leak {per_attack.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    a, b = out["results"]["mix"], out["results"]["best_single"]
    out["primary_test_passed"] = bool(a["ci95"][1] < b["ci95"][0])
    print("Primary test (mix lower, non-overlapping CIs):", out["primary_test_passed"])
    (DATA_DIR / f"{prefix}heldout{model_tag}_results.json").write_text(json.dumps(out, indent=2))
    print("Usage:", client.usage_summary())


if __name__ == "__main__":
    main()

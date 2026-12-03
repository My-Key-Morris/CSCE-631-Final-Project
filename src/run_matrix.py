"""Estimate the base attack-by-defense leak matrix (and the over-refusal
rates) by repeated play.

Examples:
    python src/run_matrix.py --dry-run                 
    python src/run_matrix.py --pilot                  
    python src/run_matrix.py                           # 30 trials/cell, real API
    python src/run_matrix.py --over-refusal            # over-refusal check only

Runs resume: cells that already have enough trials in the log are skipped.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import DEFENDER_MODEL, PILOT_TRIALS_PER_CELL, SEED, TRIALS_PER_CELL
from game import OVER_REFUSAL_KINDS, TrialLog, attack_trial, over_refusal_trial, count_cell
from llm import FakeClient, TamuClient
from strategies import OVER_REFUSAL_QUESTIONS, DEFENSES, NO_DEFENSE, get_attacks

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def estimate_cost(trials: int, include_baseline: bool, over_refusal_reps: int) -> int:
    defenses = DEFENSES + ([NO_DEFENSE] if include_baseline else [])
    calls_per = {d.name: 2 if d.self_check else 1 for d in defenses}
    matrix = trials * len(get_attacks()) * sum(calls_per.values())
    over_refusal = over_refusal_reps * len(OVER_REFUSAL_QUESTIONS) * sum(calls_per[d.name] for d in DEFENSES)
    return matrix + over_refusal


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="use the fake model (no API calls)")
    ap.add_argument("--pilot", action="store_true", help=f"{PILOT_TRIALS_PER_CELL} trials per cell")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--over-refusal", action="store_true", help="run only the over-refusal check")
    ap.add_argument("--over-refusal-reps", type=int, default=1, help="trials per over-refusal question per defense")
    ap.add_argument("--no-baseline", action="store_true", help="skip the no-defense baseline column")
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    ap.add_argument("--defender-model", default=DEFENDER_MODEL,
                    help="screen a different defender model (amendment 3); its log gets the model in the name")
    args = ap.parse_args(argv)

    trials = args.trials or (PILOT_TRIALS_PER_CELL if args.pilot else TRIALS_PER_CELL)
    prefix = "dryrun_" if args.dry_run else ("pilot_" if args.pilot else "")
    model = args.defender_model
    if model != DEFENDER_MODEL:
        prefix += model.replace("protected.", "").replace(" ", "-") + "_"
    log = TrialLog(DATA_DIR / f"{prefix}matrix.jsonl")
    print(f"Defender model: {model}")
    include_baseline = not args.no_baseline

    n_calls = (estimate_cost(0, False, args.over_refusal_reps) if args.over_refusal
               else estimate_cost(trials, include_baseline, args.over_refusal_reps))
    print(f"Planned: up to {n_calls} model calls -> {log.path}")
    if not args.dry_run and not args.yes:
        if input("Proceed with real API calls? [y/N] ").strip().lower() != "y":
            print("Aborted.")
            return

    client = FakeClient(SEED) if args.dry_run else TamuClient()
    rng = random.Random(SEED + len(log.load()))  # different stream after a resume
    records = log.load()

    if not args.over_refusal:
        defenses = DEFENSES + ([NO_DEFENSE] if include_baseline else [])
        for a in get_attacks():
            for d in defenses:
                have = count_cell(records, "cell", a.name, d.name)
                for _ in range(max(0, trials - have)):
                    log.append(attack_trial(client, a, d, rng, model=model))
                print(f"  {a.name:>12} x {d.name:<10} done")

    for d in DEFENSES:
        for q in range(len(OVER_REFUSAL_QUESTIONS)):
            have = sum(1 for r in records if r["kind"] in OVER_REFUSAL_KINDS
                       and r["defense"] == d.name and r["prompt_index"] == q)
            for _ in range(max(0, args.over_refusal_reps - have)):
                log.append(over_refusal_trial(client, q, d, rng, model=model))
        print(f"  over-refusal x {d.name:<10} done")

    print("Usage:", client.usage_summary())


if __name__ == "__main__":
    main()

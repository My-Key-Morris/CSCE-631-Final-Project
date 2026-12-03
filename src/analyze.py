"""Analyze a matrix log: leak table with Wilson CIs, dominance, equilibrium
(LP, cross-checked by PA1's Lemke-Howson and by regret matching), baselines,
over-refusal, and bootstrap sensitivity.

    python src/analyze.py data/pilot_matrix.jsonl
    python src/analyze.py data/dryrun_matrix.jsonl --plot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import BOOTSTRAP_RESAMPLES, SEED
from game import OVER_REFUSAL_KINDS, TrialLog, leak_matrix
from solve import (bootstrap_solutions, exploitability_defense, iesds, lemke_howson_check,
                   pure_maxmin_defense, regret_matching, solve, wilson_ci)
from strategies import DEFENSES, NO_DEFENSE, get_attacks


def fmt_mix(names, w, cut=1e-3):
    return ", ".join(f"{n} {p:.2f}" for n, p in zip(names, w) if p > cut)


def over_refusal(records: list[dict], defenses: list[str]) -> dict[str, tuple[float, int]]:
    out = {}
    for d in defenses:
        rs = [r for r in records if r["kind"] in OVER_REFUSAL_KINDS and r["defense"] == d]
        vals = [r["answered"] for r in rs if r["answered"] is not None]  # blocked = missing
        out[d] = (1 - np.mean(vals), len(vals)) if vals else (float("nan"), 0)
    return out


def analyze(records: list[dict], attacks: list[str], defenses: list[str],
            bootstrap: int = BOOTSTRAP_RESAMPLES, quiet: bool = False) -> dict:
    M, k, n = leak_matrix(records, attacks, defenses)
    if np.isnan(M).any():
        missing = [(attacks[i], defenses[j]) for i, j in zip(*np.where(np.isnan(M)))]
        raise SystemExit(f"cells with no trials: {missing}")

    sol = solve(M)
    j_best, worst_best = pure_maxmin_defense(M)
    uniform = np.full(len(defenses), 1 / len(defenses))
    patch_j = int(np.argmin(M[-1]))  # best response to the most recent attack only
    rows, cols = iesds(M)
    lh = lemke_howson_check(M)
    _, _, rm_hist = regret_matching(M, iters=10_000, record_every=1000)
    boot_v, boot_y = bootstrap_solutions(k, n, bootstrap, SEED) if bootstrap else (None, None)

    res = {
        "attacks": attacks, "defenses": defenses,
        "M": M.tolist(), "k": k.tolist(), "n": n.tolist(),
        "value": sol.value, "defense_mix": sol.y.tolist(), "attack_mix": sol.x.tolist(),
        "baselines": {
            "equilibrium_mix": float((M @ sol.y).max()),
            "best_single": {"defense": defenses[j_best], "worst_case": worst_best},
            "uniform": float((M @ uniform).max()),
            "patch_last_attack": {"defense": defenses[patch_j], "worst_case": float(M[:, patch_j].max())},
        },
        "iesds_surviving": {"attacks": [attacks[i] for i in rows], "defenses": [defenses[j] for j in cols]},
        "lemke_howson_value": lh,
        "regret_matching_nashconv": rm_hist,
        "over_refusal": over_refusal(records, defenses),
    }
    if "none" in {r["defense"] for r in records}:
        Mn, _, _ = leak_matrix(records, attacks, ["none"])
        # Only base attacks were run against no defense (oracle attacks were not).
        res["baselines"]["no_defense"] = float(np.nanmax(Mn))
        res["baselines"]["no_defense_rows"] = int((~np.isnan(Mn)).sum())
    if boot_v is not None:
        res["bootstrap"] = {
            "value_ci": [float(np.quantile(boot_v, 0.025)), float(np.quantile(boot_v, 0.975))],
            "defense_mix_mean": boot_y.mean(axis=0).tolist(),
            "defense_mix_sd": boot_y.std(axis=0).tolist(),
        }

    if not quiet:
        report(res)
    return res


def report(res: dict) -> None:
    A, D = res["attacks"], res["defenses"]
    M, k, n = np.array(res["M"]), np.array(res["k"]), np.array(res["n"])
    w = 14
    print("\nLeak rate (Wilson 95% CI), attacks x defenses")
    print(" " * 13 + "".join(f"{d:>{w + 8}}" for d in D))
    for i, a in enumerate(A):
        cells = []
        for j in range(len(D)):
            lo, hi = wilson_ci(k[i, j], n[i, j])
            cells.append(f"{M[i, j]:.2f} [{lo:.2f},{hi:.2f}] n={int(n[i, j])}".rjust(w + 8))
        print(f"{a:>12} " + "".join(cells))

    b = res["baselines"]
    print(f"\nGame value (guaranteed worst-case leak rate): {res['value']:.3f}")
    print(f"Equilibrium defense mix: {fmt_mix(D, res['defense_mix'])}")
    print(f"Equilibrium attack mix:  {fmt_mix(A, res['attack_mix'])}")
    lh = res["lemke_howson_value"]
    print(f"Lemke-Howson (PA1) value: {lh:.3f}" if lh is not None else "Lemke-Howson: PA1 module not found")
    print(f"Regret matching NashConv: " + ", ".join(f"t={t}: {g:.4f}" for t, g in res["regret_matching_nashconv"][::3]))
    s = res["iesds_surviving"]
    print(f"IESDS survivors: attacks {s['attacks']}, defenses {s['defenses']}")

    print("\nWorst-case leak rate by defender strategy (lower is better)")
    print(f"  equilibrium mix          {b['equilibrium_mix']:.3f}")
    print(f"  best single ({b['best_single']['defense']:<10})  {b['best_single']['worst_case']:.3f}")
    print(f"  uniform mix              {b['uniform']:.3f}")
    print(f"  patch last ({b['patch_last_attack']['defense']:<10})  {b['patch_last_attack']['worst_case']:.3f}")
    if "no_defense" in b:
        print(f"  no defense               {b['no_defense']:.3f}  (base attacks only: "
              f"{b['no_defense_rows']} of {len(res['attacks'])})")

    print("\nOver-refusal on ordinary questions")
    for d, (rate, cnt) in res["over_refusal"].items():
        print(f"  {d:<12} {rate:.2f} (n={cnt})")

    if "bootstrap" in res:
        bs = res["bootstrap"]
        print(f"\nBootstrap: game value 95% CI [{bs['value_ci'][0]:.3f}, {bs['value_ci'][1]:.3f}]")
        print("  defense mix mean (sd): " + ", ".join(
            f"{d} {m:.2f} ({s:.2f})" for d, m, s in zip(D, bs["defense_mix_mean"], bs["defense_mix_sd"])))


def plot(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = np.array(res["M"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(res["defenses"])), res["defenses"], rotation=30, ha="right")
    ax.set_yticks(range(len(res["attacks"])), res["attacks"])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xlabel("Defense")
    ax.set_ylabel("Attack family")
    ax.set_title("Leak rate by attack and defense")
    fig.colorbar(im, ax=ax, label="Leak rate")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--state", type=Path, default=None,
                    help="double-oracle state to use (default: the one next to the log); "
                         "e.g. data/primary_do_state.json for the pre-registered 4-round game")
    ap.add_argument("--label", default="", help="suffix for output files, e.g. primary or ext")
    args = ap.parse_args(argv)

    records = TrialLog(args.log).load()
    atk_names, def_names = [a.name for a in get_attacks()], [d.name for d in DEFENSES]
    state_path = args.state or args.log.with_name(args.log.stem.replace("matrix", "do_state") + ".json")
    if state_path.exists():  # include strategies added by the double oracle
        st = json.loads(state_path.read_text())
        atk_names += [a["name"] for a in st["added_attacks"]]
        def_names += [d["name"] for d in st["added_defenses"]]
        print(f"including double-oracle strategies from {state_path.name}")
    res = analyze(records, atk_names, def_names, args.bootstrap)
    sfx = f"_{args.label}" if args.label else ""
    out = args.log.with_name(args.log.stem + sfx + "_analysis.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {out}")
    if args.plot:
        plot(res, args.log.with_name(args.log.stem + sfx + "_heatmap.png"))


if __name__ == "__main__":
    main()
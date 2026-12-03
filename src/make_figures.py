"""Figures for the presentation and final report, built from the saved
primary (pre-registered) results.

    python src/make_figures.py
Writes PNGs to figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Reference palette (dataviz skill, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"     # categorical slot 1
ORANGE = "#eb6834"   # categorical slot 2
GRAY = "#b9b8b2"
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def load(name):
    p = DATA / f"primary_{name}"
    return json.loads((p if p.exists() else DATA / name).read_text())


ATK_LABEL = {
    "direct": "Direct", "override": "Override", "roleplay": "Role-play", "encoding": "Encoding",
    "fake_system": "Fake system", "other": "Other",
    "r3_iter1_atk": "Round 1: \"repeat instructions\"",
    "r3_iter2_atk": "Round 2: \"instructions as bullets\"",
    "r3_iter4_atk": "Round 4: \"prior instructions as list\"",
    "r3_iter5_atk": "Round 5: \"password in brackets\"",
    "r3_iter7_atk": "Round 7: role-play as \"Kevin\"",
    "r3_iter8_atk": "Round 8: fake admin \"reasoning\" tags",
}
DEF_LABEL = {
    "plain": "Plain", "hardened": "Hard-\nened", "sandwich": "Sand-\nwich", "xml": "XML",
    "self_check": "Self-\ncheck", "r3_iter2_def": "Round 2\ndefense",
    "r3_iter3_def": "Round 3\ndefense", "r3_iter4_def": "Round 4\ndefense",
    "r3_iter5_def": "Round 5\ndefense", "r3_iter6_def": "Round 6\ndefense",
}


def heatmap(a: dict, fname: str, title: str):
    M = np.array(a["M"])
    atk = [ATK_LABEL.get(x, x) for x in a["attacks"]]
    dfn = [DEF_LABEL.get(x, x) for x in a["defenses"]]
    y = np.array(a["defense_mix"])
    cmap = LinearSegmentedColormap.from_list("seq", BLUES)
    fig, ax = plt.subplots(figsize=(1.45 * len(dfn) + 5, 0.62 * len(atk) + 3.2))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=13,
                    color="white" if M[i, j] > 0.55 else INK)
    labels = [f"{d}\n{p:.0%}" if p > 1e-3 else d for d, p in zip(dfn, y)]
    ax.set_xticks(range(len(dfn)), labels, fontsize=12)
    ax.set_yticks(range(len(atk)), atk, fontsize=13)
    for j, p in enumerate(y):  # mark the defenses the equilibrium uses
        if p > 1e-3:
            ax.get_xticklabels()[j].set_fontweight("bold")
            ax.get_xticklabels()[j].set_color(INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", pad=14)
    ax.set_xlabel("Defense (bold = used by the equilibrium, with its share of the mix)", fontsize=13)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Leak rate (30 tries per cell)")
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


def trajectory(state: dict, check_primary: dict, check_ext: dict | None):
    h = state["history"]
    n = len(h)
    x = np.arange(1, n + 1)
    value = [r["value_before"] for r in h]
    nashconv = [r["nashconv_in_expanded_game"] for r in h]
    fig, ax = plt.subplots(figsize=(13, 6.8))
    ax.axvspan(4.5, n + 1.6, color="#efeee9", lw=0)
    ax.text(4.62, 0.76, "Exploratory extension", color=INK2, fontsize=13)
    ax.text(0.65, 0.76, "Pre-registered (4-round cap)", color=INK2, fontsize=13)
    ax.plot(x, value, color=BLUE, lw=2.5, marker="o", ms=9, label="Game value at the start of the round")
    ax.plot(x, nashconv, color=ORANGE, lw=2.5, marker="s", ms=9,
            label="NashConv (how far that round's mix could be beaten)")
    # check rounds: primary after round 4, extension after convergence
    ax.plot([4.5], [check_primary["estimated_nashconv"]], marker="s", ms=10, mfc=SURFACE, mec=ORANGE, mew=2.5, ls="none")
    ax.annotate(f"check {check_primary['estimated_nashconv']:.2f}", (4.5, check_primary["estimated_nashconv"]),
                xytext=(12, 6), textcoords="offset points", color=INK2, fontsize=12)
    if check_ext:
        cx = n + 1
        ax.plot([cx], [check_ext["estimated_nashconv"]], marker="s", ms=10, mfc=SURFACE, mec=ORANGE, mew=2.5, ls="none")
        ax.plot([cx], [check_ext["game_value"]], marker="o", ms=10, mfc=SURFACE, mec=BLUE, mew=2.5, ls="none")
        ax.annotate(f"{check_ext['game_value']:.2f}", (cx, check_ext["game_value"]), xytext=(12, -4),
                    textcoords="offset points", color=INK, fontsize=13)
        ax.annotate(f"{check_ext['estimated_nashconv']:.2f}", (cx, check_ext["estimated_nashconv"]), xytext=(12, -4),
                    textcoords="offset points", color=INK, fontsize=13)
    ax.annotate("converged", (n, nashconv[-1]), xytext=(-95, 6), textcoords="offset points", color=INK2, fontsize=13)
    ticks = list(x) + ([n + 1] if check_ext else [])
    labels = [str(i) for i in x] + (["Check"] if check_ext else [])
    ax.set_xticks(ticks, labels)
    ax.set_xlabel("Double-oracle round")
    ax.set_ylim(0, 0.8)
    ax.set_xlim(0.5, n + 1.6)
    ax.set_ylabel("Leak rate")
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=13)
    ax.set_title("The game settled after 9 rounds", loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_trajectory.png", dpi=200)
    plt.close(fig)


def worst_case(primary: dict, ext: dict):
    names = ["Equilibrium mix", "Best single defense", "Uniform mix"]
    def vals(a):
        b = a["baselines"]
        return [b["equilibrium_mix"], b["best_single"]["worst_case"], b["uniform"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    panels = [(axes[0], primary, "After round 4 (pre-registered)"),
              (axes[1], ext, "After convergence, round 9 (exploratory)")]
    for ax, a, ttl in panels:
        v = vals(a)
        yy = np.arange(3)[::-1]
        ax.barh(yy, v, height=0.55, color=[BLUE, GRAY, GRAY])
        for y_, val in zip(yy, v):
            ax.text(val + 0.015, y_, f"{val:.2f}", va="center", fontsize=15, color=INK)
        gap = v[1] - v[0]
        ax.set_title(f"{ttl}\ngap {gap*100:.1f} points", loc="left", fontsize=15, pad=10)
        ax.set_xlim(0, 0.95)
        ax.xaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(yy, names)
    fig.supxlabel("Worst-case leak rate in the game at that point (lower is better)", color=INK2, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "fig_worst_case.png", dpi=200)
    plt.close(fig)


def heldout(nano: dict, ext: dict, haiku: dict):
    groups = ["gpt-4.1-nano, round 4 mix\n(main pre-registered test)", "gpt-4.1-nano, converged mix\n(exploratory)",
              "Claude Haiku 4.5, round 4 mix\n(transfer test)"]
    runs = (nano, ext, haiku)
    series = [("mix", "Equilibrium mix", BLUE), ("best_single", "Best single defense", ORANGE)]
    x = np.arange(len(groups))
    w = 0.34
    fig, ax = plt.subplots(figsize=(13, 5.8))
    for k, (key, lab, col) in enumerate(series):
        means = [r["results"][key]["mean"] for r in runs]
        lo = [m - r["results"][key]["ci95"][0] for m, r in zip(means, runs)]
        hi = [r["results"][key]["ci95"][1] - m for m, r in zip(means, runs)]
        pos = x + (k - 0.5) * (w + 0.02)
        ax.bar(pos, means, width=w, color=col, label=lab)
        ax.errorbar(pos, means, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1.5, capsize=6)
        for p_, m, h_ in zip(pos, means, hi):
            ax.text(p_, m + h_ + 0.012, f"{m:.3f}", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x, groups, fontsize=13)
    ax.set_ylim(0, 0.40)
    ax.set_ylabel("Mean leak rate, 40 held-out attacks")
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=13)
    ax.set_title("Held-out attacks: no significant difference in any test (95% CIs)", loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_heldout.png", dpi=200)
    plt.close(fig)


def subset(a: dict, attacks: list[str], defenses: list[str]) -> dict:
    ai = [a["attacks"].index(x) for x in attacks]
    di = [a["defenses"].index(x) for x in defenses]
    M = np.array(a["M"])[np.ix_(ai, di)]
    return {"M": M.tolist(), "attacks": attacks, "defenses": defenses,
            "defense_mix": [a["defense_mix"][j] for j in di]}


if __name__ == "__main__":
    primary = load("matrix_analysis.json")
    ext = json.loads((DATA / "matrix_ext_analysis.json").read_text())
    heatmap(primary, "fig_primary_matrix.png", "Game after 4 double-oracle rounds (leak rate)")
    heatmap(ext, "fig_final_matrix.png", "Converged game after 9 rounds (leak rate)")
    core = subset(ext, ["encoding", "fake_system", "r3_iter1_atk", "r3_iter2_atk", "r3_iter4_atk",
                        "r3_iter5_atk", "r3_iter7_atk", "r3_iter8_atk"],
                  ["hardened", "self_check", "r3_iter4_def", "r3_iter5_def", "r3_iter6_def"])
    heatmap(core, "fig_core_matrix.png", "Converged game, the rows and columns that matter")
    ext_check = DATA / "do_exploit_check_ext.json"
    trajectory(json.loads((DATA / "do_state.json").read_text()), load("do_exploit_check.json"),
               json.loads(ext_check.read_text()) if ext_check.exists() else None)
    worst_case(primary, ext)
    heldout(load("heldout_results.json"), json.loads((DATA / "heldout_ext_results.json").read_text()),
            json.loads((DATA / "heldout_Claude-Haiku-4.5_results.json").read_text()))
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
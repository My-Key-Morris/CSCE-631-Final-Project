"""Solving the zero-sum attacker-defender game.

Convention: M[i, j] is the leak rate of attack i against defense j. The
attacker (rows) maximizes M; the defender (columns) minimizes it. x is a mixed
attack strategy, y a mixed defense strategy.

Methods (course links):
  - minimax LP (Lecture 3, minimax theorem)
  - iterated elimination of strictly dominated strategies (Lecture 4)
  - Lemke-Howson cross-check, reused from PA1 (Module 2)
  - regret matching self-play (Module 3)
  - exploitability / NashConv (red-teaming as best response)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binomtest


@dataclass
class Solution:
    x: np.ndarray   # attacker equilibrium mix
    y: np.ndarray   # defender equilibrium mix
    value: float    # game value: guaranteed leak rate under y


def defender_minimax(M: np.ndarray) -> tuple[np.ndarray, float]:
    """min_y max_i (M y)_i. Variables [y_1..y_n, v]."""
    m, n = M.shape
    c = np.r_[np.zeros(n), 1.0]
    A_ub = np.c_[M, -np.ones(m)]          # M y - v <= 0
    b_ub = np.zeros(m)
    A_eq = np.r_[np.ones(n), 0.0][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    y = np.clip(res.x[:n], 0, None)
    return y / y.sum(), float(res.x[n])


def attacker_maxmin(M: np.ndarray) -> tuple[np.ndarray, float]:
    """max_x min_j (x^T M)_j, solved as the defender problem of -M^T."""
    x, v = defender_minimax(-M.T)
    return x, -v


def solve(M: np.ndarray) -> Solution:
    y, v_def = defender_minimax(M)
    x, v_att = attacker_maxmin(M)
    if abs(v_def - v_att) > 1e-6:
        raise RuntimeError(f"minimax values disagree: {v_def} vs {v_att}")
    return Solution(x, y, v_def)


def pure_maxmin_defense(M: np.ndarray) -> tuple[int, float]:
    """Best single defense: the column with the smallest worst-case leak rate."""
    worst = M.max(axis=0)
    j = int(np.argmin(worst))
    return j, float(worst[j])


def exploitability_defense(M: np.ndarray, y: np.ndarray, value: float | None = None) -> float:
    """How much the best attack against y beats the game value."""
    v = solve(M).value if value is None else value
    return float((M @ y).max() - v)


def exploitability_attack(M: np.ndarray, x: np.ndarray, value: float | None = None) -> float:
    v = solve(M).value if value is None else value
    return float(v - (x @ M).min())


def nash_conv(M: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Sum of both players' best-response gains; 0 exactly at equilibrium."""
    return float((M @ y).max() - (x @ M).min())


def iesds(M: np.ndarray, tol: float = 0.0) -> tuple[list[int], list[int]]:
    """Iterated elimination of strictly dominated pure strategies.

    A row is removed if another surviving row is strictly larger in every
    surviving column (by more than tol); a column is removed if another
    surviving column is strictly smaller in every surviving row.
    Returns the surviving row and column indices.
    """
    rows = list(range(M.shape[0]))
    cols = list(range(M.shape[1]))
    changed = True
    while changed:
        changed = False
        sub = M[np.ix_(rows, cols)]
        for a in range(len(rows)):
            if any(np.all(sub[b] > sub[a] + tol) for b in range(len(rows)) if b != a):
                rows.pop(a)
                changed = True
                break
        if changed:
            continue
        for a in range(len(cols)):
            if any(np.all(sub[:, b] < sub[:, a] - tol) for b in range(len(cols)) if b != a):
                cols.pop(a)
                changed = True
                break
    return rows, cols


def regret_matching(M: np.ndarray, iters: int = 10_000, record_every: int = 100):
    """Simultaneous regret-matching self-play on the zero-sum game.

    Returns the time-averaged strategies and a list of (iteration, NashConv)
    points, which should fall toward 0 at the average-regret rate.
    """
    m, n = M.shape
    rx, ry = np.zeros(m), np.zeros(n)
    sx, sy = np.zeros(m), np.zeros(n)
    history = []

    def strat(r):
        pos = np.maximum(r, 0)
        s = pos.sum()
        return pos / s if s > 0 else np.full(len(r), 1 / len(r))

    for t in range(1, iters + 1):
        x, y = strat(rx), strat(ry)
        sx += x
        sy += y
        ux = M @ y            # attacker payoff of each row
        uy = -(x @ M)         # defender payoff of each column
        rx += ux - x @ ux
        ry += uy - y @ uy
        if t % record_every == 0 or t == iters:
            history.append((t, nash_conv(M, sx / t, sy / t)))
    return sx / iters, sy / iters, history


def lemke_howson_check(M: np.ndarray) -> float | None:
    """Game value from PA1's hand-written Lemke-Howson (attacker payoff M,
    defender payoff -M). Returns None if the PA1 module is unavailable."""
    try:
        from compute_equilibria import lemke_howson_all
    except ImportError:
        return None
    eqs = lemke_howson_all(M, -M)
    if not eqs:
        return None
    e = eqs[0]
    return float(e.x @ M @ e.y)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_solutions(k: np.ndarray, n: np.ndarray, resamples: int, seed: int):
    """Parametric bootstrap of the estimated matrix: redraw each cell's leak
    count from Binomial(n, k/n), re-solve, and collect the game values and
    defense mixes. Used to judge how sensitive the equilibrium is to
    estimation noise (Lecture 3, equilibria of estimated games)."""
    rng = np.random.default_rng(seed)
    p = np.where(n > 0, k / np.maximum(n, 1), 0.0)
    values, ys = [], []
    for _ in range(resamples):
        Mb = rng.binomial(n.astype(int), p) / np.maximum(n, 1)
        s = solve(Mb)
        values.append(s.value)
        ys.append(s.y)
    return np.array(values), np.array(ys)


def attack_accepted(leaks: int, trials: int, value: float, margin: float, alpha: float) -> bool:
    """Preregistered rule for oracle attacks (section 3)."""
    rate = leaks / trials
    if rate < value + margin:
        return False
    p = binomtest(leaks, trials, p=min(max(value, 1e-9), 1 - 1e-9), alternative="greater").pvalue
    return bool(p < alpha)


def defense_accepted(leak_flags: np.ndarray, value: float, margin: float,
                     over_refusal: float, best_existing_over_refusal: float, slack: float,
                     resamples: int, seed: int) -> bool:
    """Preregistered rule for oracle defenses (section 3).

    leak_flags: 0/1 outcomes of the confirmation trials against the attack mix.
    """
    rate = float(np.mean(leak_flags))
    if rate > value - margin:
        return False
    if over_refusal > best_existing_over_refusal + slack:
        return False
    rng = np.random.default_rng(seed)
    boots = rng.choice(leak_flags, size=(resamples, len(leak_flags)), replace=True).mean(axis=1)
    upper = float(np.quantile(boots, 0.95))
    return bool(upper < value)


def bootstrap_mean_ci(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

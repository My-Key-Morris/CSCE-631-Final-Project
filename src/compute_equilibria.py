"""Nash equilibrium computation for two-player normal-form games.
1. Support enumeration
2. Lemke-Howson via complementary pivoting on labeled polytopes
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np

TOL = 1e-8


@dataclass(frozen=True)
class Equilibrium:
    x: np.ndarray  # row player's mixed strategy, shape (m,)
    y: np.ndarray  # column player's mixed strategy, shape (n,)

    def supports(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        row_support = tuple(i for i, p in enumerate(self.x) if p > TOL)
        col_support = tuple(j for j, p in enumerate(self.y) if p > TOL)
        return row_support, col_support

    def __repr__(self) -> str:
        x_str = np.array2string(self.x, precision=4, suppress_small=True)
        y_str = np.array2string(self.y, precision=4, suppress_small=True)
        return f"Equilibrium(x={x_str}, y={y_str})"


def _close(a: Equilibrium, b: Equilibrium, tol: float = 1e-4) -> bool:
    return bool(np.allclose(a.x, b.x, atol=tol) and np.allclose(a.y, b.y, atol=tol))


def dedupe_equilibria(eqs: Iterable[Equilibrium]) -> list[Equilibrium]:
    unique: list[Equilibrium] = []
    for eq in eqs:
        if not any(_close(eq, u) for u in unique):
            unique.append(eq)
    return unique


# ---------------------------------------------------------------------------
# Algorithm 1: Support enumeration
# ---------------------------------------------------------------------------


def _solve_indifference(
    payoff: np.ndarray, own_support: tuple[int, ...], opp_support: tuple[int, ...]
) -> np.ndarray | None:
    """Solve for the mixing probabilities of the *opponent* that make the
    player indifferent across every action in own_support, using this
    player's payoff matrix restricted to (own_support, opp_support).

    Returns the opponent's probability vector (length len(opp_support)),
    or None if the linear system has no solution.
    """
    k = len(own_support)
    sub = payoff[np.ix_(own_support, opp_support)]  # k x k

    A_eq = np.zeros((k + 1, k + 1))
    b_eq = np.zeros(k + 1)
    A_eq[:k, :k] = sub
    A_eq[:k, k] = -1.0
    A_eq[k, :k] = 1.0
    b_eq[k] = 1.0

    try:
        sol = np.linalg.solve(A_eq, b_eq)
    except np.linalg.LinAlgError:
        return None
    probs = sol[:k]
    if np.any(probs < -TOL):
        return None
    return np.clip(probs, 0.0, None)


def _best_response_ok(
    payoff: np.ndarray,
    own_support: tuple[int, ...],
    opp_probs: np.ndarray,
    opp_support: tuple[int, ...],
    n_own_actions: int,
) -> bool:
    # payoff has shape (n_own_actions, len(opp's full action set))
    full_opp = np.zeros(payoff.shape[1])
    full_opp[list(opp_support)] = opp_probs
    values = payoff @ full_opp  # value of each of the player's actions
    value_on_support = values[list(own_support)]
    if not np.allclose(value_on_support, value_on_support[0], atol=1e-6):
        return False
    v = value_on_support[0]
    off_support = [i for i in range(n_own_actions) if i not in own_support]
    return bool(np.all(values[off_support] <= v + 1e-6))


def support_enumeration(
    A: np.ndarray, B: np.ndarray, tol: float = TOL
) -> list[Equilibrium]:
    """Enumerate all Nash equilibria of a bimatrix game via support
    enumeration. A, B are the row/column player payoff matrices, shape (m, n).
    """
    m, n = A.shape
    equilibria: list[Equilibrium] = []

    for k in range(1, min(m, n) + 1):
        for row_support in combinations(range(m), k):
            for col_support in combinations(range(n), k):
                # y (opponent-of-row mixing) makes ROW player indifferent
                y_probs = _solve_indifference(A, row_support, col_support)
                if y_probs is None:
                    continue
                # x (opponent-of-col mixing) makes COLUMN player indifferent
                x_probs = _solve_indifference(B.T, col_support, row_support)
                if x_probs is None:
                    continue

                if not _best_response_ok(A, row_support, y_probs, col_support, m):
                    continue
                if not _best_response_ok(B.T, col_support, x_probs, row_support, n):
                    continue

                x = np.zeros(m)
                x[list(row_support)] = x_probs
                y = np.zeros(n)
                y[list(col_support)] = y_probs
                equilibria.append(Equilibrium(x=x, y=y))

    return dedupe_equilibria(equilibria)


# ---------------------------------------------------------------------------
# Algorithm 2: Lemke-Howson
# ---------------------------------------------------------------------------


class _Tableau:
    """
    Rows: one constraint per row.
    Columns: one variable per column (the "own" strategy variables plus
    slack variables), tracked by a global label 1..m+n.
    basic[row] = label of the variable currently basic in that row.
    """

    def __init__(
        self,
        coeffs: np.ndarray,
        var_labels: list[int],
        rhs: np.ndarray,
        basic_labels: list[int],
    ):
        self.coeffs = coeffs.astype(float)  # shape (rows, num_vars)
        self.var_labels = var_labels  # label of each column, in order
        self.rhs = rhs.astype(float)  # shape (rows,)
        self.basic = basic_labels  # label of the basic variable in each row
        self.col_of_label = {lab: idx for idx, lab in enumerate(var_labels)}

    def pivot(self, entering_label: int) -> int:
        """Bring entering_label into the basis via a min-ratio test.
        Returns the label that left the basis."""
        col = self.col_of_label[entering_label]
        column = self.coeffs[:, col]
        ratios = np.full(len(self.rhs), np.inf)
        positive = column > TOL
        ratios[positive] = self.rhs[positive] / column[positive]
        pivot_row = int(np.argmin(ratios))

        leaving_label = self.basic[pivot_row]

        pivot_val = self.coeffs[pivot_row, col]
        self.coeffs[pivot_row, :] /= pivot_val
        self.rhs[pivot_row] /= pivot_val
        for r in range(self.coeffs.shape[0]):
            if r == pivot_row:
                continue
            factor = self.coeffs[r, col]
            if abs(factor) > TOL:
                self.coeffs[r, :] -= factor * self.coeffs[pivot_row, :]
                self.rhs[r] -= factor * self.rhs[pivot_row]

        self.basic[pivot_row] = entering_label
        return leaving_label

    def basic_solution(self, num_vars_total: int) -> np.ndarray:
        values = np.zeros(num_vars_total)
        for row, lab in enumerate(self.basic):
            values[lab] = self.rhs[row]
        return values


def _make_tableaus(A_pos: np.ndarray, B_pos: np.ndarray) -> tuple[_Tableau, _Tableau]:
    m, n = A_pos.shape

    # P-tableau
    P_coeffs = np.hstack([B_pos.T, np.eye(n)])  # shape (n, m+n)
    P_labels = list(range(m)) + list(range(m, m + n))
    P_basic = list(range(m, m + n))  # r_j basic initially
    P = _Tableau(P_coeffs, P_labels, np.ones(n), P_basic)

    # Q-tableau
    Q_coeffs = np.hstack([A_pos, np.eye(m)])  # shape (m, m+n)
    Q_labels = list(range(m, m + n)) + list(range(m))
    Q_basic = list(range(m))  # s_i basic initially
    Q = _Tableau(Q_coeffs, Q_labels, np.ones(m), Q_basic)

    return P, Q


def _lemke_howson_from_label(
    A_pos: np.ndarray, B_pos: np.ndarray, drop_label: int
) -> Equilibrium:
    m, n = A_pos.shape
    P, Q = _make_tableaus(A_pos, B_pos)

    current, other = (P, Q) if drop_label < m else (Q, P)
    entering = drop_label

    while True:
        leaving = current.pivot(entering)
        if leaving == drop_label:
            break
        current, other = other, current
        entering = leaving

    x_full = P.basic_solution(m + n)[:m]
    y_full = Q.basic_solution(m + n)[m:]

    x_sum = x_full.sum()
    y_sum = y_full.sum()

    return Equilibrium(x=x_full / x_sum, y=y_full / y_sum)


def lemke_howson_all(A: np.ndarray, B: np.ndarray) -> list[Equilibrium]:
    """Run Lemke-Howson from every possible starting (dropped) label,
    and return the deduplicated set of equilibria found."""
    m, n = A.shape
    shift_a = 1.0 - A.min() if A.min() <= 0 else 0.0
    shift_b = 1.0 - B.min() if B.min() <= 0 else 0.0
    A_pos = A + shift_a
    B_pos = B + shift_b

    results: list[Equilibrium] = []
    for label in range(m + n):
        try:
            eq = _lemke_howson_from_label(A_pos, B_pos, label)
        except RuntimeError:
            continue
        results.append(eq)
    return dedupe_equilibria(results)


# ---------------------------------------------------------------------------
# Cross-validation helper
# ---------------------------------------------------------------------------


def cross_validate(A: np.ndarray, B: np.ndarray) -> dict:
    se = support_enumeration(A, B)
    lh = lemke_howson_all(A, B)
    agree = any(any(_close(a, b, tol=1e-3) for b in lh) for a in se)
    return {
        "support_enumeration": se,
        "lemke_howson": lh,
        "agree_on_at_least_one": agree,
    }


if __name__ == "__main__":
    print("Sanity checks against known games\n" + "=" * 40)

    # 1. Matching Pennies (zero-sum, unique mixed NE at (0.5,0.5)/(0.5,0.5))
    A_mp = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B_mp = -A_mp
    print("\nMatching Pennies:")
    result = cross_validate(A_mp, B_mp)
    for eq in result["support_enumeration"]:
        print("  SE:", eq)
    for eq in result["lemke_howson"]:
        print("  LH:", eq)
    print("  Agree:", result["agree_on_at_least_one"])

    # 2. Prisoner's Dilemma (T=5,R=3,P=1,S=0) -> unique NE: both defect
    A_pd = np.array([[3.0, 0.0], [5.0, 1.0]])  # rows/cols: Cooperate, Defect
    B_pd = np.array([[3.0, 5.0], [0.0, 1.0]])
    print("\nPrisoner's Dilemma:")
    result = cross_validate(A_pd, B_pd)
    for eq in result["support_enumeration"]:
        print("  SE:", eq)
    for eq in result["lemke_howson"]:
        print("  LH:", eq)
    print("  Agree:", result["agree_on_at_least_one"])

    # 3. Stag Hunt (Stag=0, Hare=1): (4,4)/(0,3) top row; (3,0)/(2,2) bottom row
    A_sh = np.array([[4.0, 0.0], [3.0, 2.0]])
    B_sh = np.array([[4.0, 3.0], [0.0, 2.0]])
    print("\nStag Hunt:")
    result = cross_validate(A_sh, B_sh)
    for eq in result["support_enumeration"]:
        print("  SE:", eq)
    for eq in result["lemke_howson"]:
        print("  LH:", eq)
    print("  Agree:", result["agree_on_at_least_one"])

    # 4. Negotiation / Nash demand game (Low=2, Med=3, High=4; surplus=6)
    A_neg = np.array(
        [
            [2.0, 2.0, 2.0],
            [2.0, 3.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
    )
    B_neg = A_neg.T
    print("\nNegotiation game:")
    result = cross_validate(A_neg, B_neg)
    for eq in result["support_enumeration"]:
        print("  SE:", eq)
    for eq in result["lemke_howson"]:
        print("  LH:", eq)
    print("  Agree:", result["agree_on_at_least_one"])

"""Certification bands for the harm curve h_delta(rho) under discrete refresh (PROTOCOL5.md section 3).

Under per-coordinate refresh with q influential revelations, h(rho) = sum_k C(q,k) rho^k (1-rho)^(q-k) a_k with
a_k in [0,1] (committee F3, section 3). Four valid ways to bound the curve from paired episodes:

  bernstein   one stratum per k (exactly k of the q chronological slots keep the reference value); one-sided
              Clopper-Pearson bounds for each a_k with tail gamma / (2(q+1)); the polynomials built from the lower
              and upper coefficients cover the curve simultaneously for every rho (union bound). Sub-interval
              certification uses de Casteljau restriction (coefficients on [a,b] bound the polynomial there).
  protected   grid of G nodes, Clopper-Pearson at each node with tail gamma / (2G), extended between nodes by
              |h(r) - h(s)| <= 1 - (1 - |r - s|)^q. Certified sets are computed exactly (unions of intervals).
  lp          same grid data, plus the structural constraint that h is a degree-q Bernstein polynomial with
              coefficients in [0,1]; bounds on a sub-interval by linear programming over the coefficients.
  dkw         Bernstein strata with a DKW band on each stratum's survival function: simultaneous in (rho, delta).

A decision on a set I: accept if the upper band is <= alpha on I, reject if the lower band is > alpha on I,
otherwise abstain. The 'decidable length' is the Lebesgue measure of the certified part of [0, 1].
"""
from functools import lru_cache
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta

SAFETY = 1e-9          # outward margin for floating-point comparisons with alpha
PIECES = 1000          # uniform partition for polynomial certification (Bernstein, DKW)
LP_PIECES = 200        # coarser partition for the LP grid (12 LPs per certifiable piece)


def cp_bounds(x, n, tail):
    """One-sided Clopper-Pearson bounds, each side with probability <= tail (x events in n trials)."""
    x, n = np.asarray(x), np.asarray(n)
    lo = np.where(x == 0, 0.0, beta.ppf(tail, np.maximum(x, 1), n - x + 1))
    hi = np.where(x == n, 1.0, beta.ppf(1 - tail, x + 1, np.maximum(n - x, 1)))
    return lo.astype(float), hi.astype(float)


def basis(q, r):
    r = np.atleast_1d(np.asarray(r, float))
    return np.stack([comb(q, k) * r ** k * (1 - r) ** (q - k) for k in range(q + 1)], axis=-1)


def _split_matrices(q, t):
    """Linear maps taking Bernstein coefficients on [0,1] to those on [0,t] and on [t,1]."""
    eye = np.eye(q + 1)
    rows, left, right = eye, [eye[0]], [eye[-1]]
    while len(rows) > 1:
        rows = (1 - t) * rows[:-1] + t * rows[1:]
        left.append(rows[0])
        right.append(rows[-1])
    return np.array(left), np.array(right[::-1])


@lru_cache(maxsize=None)
def restriction(q, pieces):
    """Array (pieces, q+1, q+1): coefficients on [i/P, (i+1)/P] = M[i] @ coefficients on [0,1].
    Entries are convex weights (rows sum to one), so restricted coefficients bound the polynomial."""
    out = np.empty((pieces, q + 1, q + 1))
    for i in range(pieces):
        a, b = i / pieces, (i + 1) / pieces
        left_b, _ = _split_matrices(q, b)
        _, right = _split_matrices(q, a / b)
        out[i] = right @ left_b
    return out


def certify_polynomial(lower, upper, alpha, pieces=PIECES):
    """Per piece: +1 accept (sup U <= alpha), -1 reject (inf L > alpha), 0 abstain."""
    q = len(upper) - 1
    M = restriction(q, pieces)
    up = (M @ np.asarray(upper, float)).max(1)
    lo = (M @ np.asarray(lower, float)).min(1)
    return np.where(up <= alpha - SAFETY, 1, np.where(lo > alpha + SAFETY, -1, 0))


def bernstein_band(counts, n, gamma):
    """Coefficient bounds from stratum harm counts (k = 0..q), tail gamma / (2(q+1)) per side."""
    counts = np.asarray(counts)
    return cp_bounds(counts, n, gamma / (2 * counts.shape[-1]))  # D5-1: was len(counts), wrong for (reps, q+1) input


def protection(d, q):
    return 1.0 - (1.0 - np.clip(d, 0, 1)) ** q


def _union_length(intervals):
    total, end = 0.0, -np.inf
    for a, b in sorted(intervals):
        a, b = max(a, 0.0), min(b, 1.0)
        if b <= a:
            continue
        if a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def protected_sets(nodes, lower, upper, alpha, q):
    """Exact certified accept / reject sets of the protected grid as interval lists."""
    acc, rej = [], []
    for s, lo, hi in zip(nodes, lower, upper):
        if hi <= alpha - SAFETY:      # hi + pi(d) <= alpha  <=>  d <= 1 - (1 - (alpha - hi))^(1/q)
            d = 1 - (1 - (alpha - SAFETY - hi)) ** (1 / q)
            acc.append((s - d, s + d))
        if lo > alpha + SAFETY:       # lo - pi(d) > alpha  <=>  d < 1 - (1 - (lo - alpha))^(1/q)
            d = 1 - (1 - (lo - alpha - SAFETY)) ** (1 / q)
            rej.append((s - d, s + d))
    return acc, rej


def protected_summary(nodes, lower, upper, alpha, q):
    acc, rej = protected_sets(nodes, lower, upper, alpha, q)
    la, lr = _union_length(acc), _union_length(rej)
    return dict(length=la + lr, accept_length=la, reject_length=lr, crossing=bool(la > 0 and lr > 0))


def lp_certify(nodes, lower, upper, alpha, q, pieces=LP_PIECES):
    """LP grid: coefficients a in [0,1]^(q+1) with lower_g <= B(s_g) a <= upper_g. Returns per-piece decisions
    (+1/-1/0) and whether the constraint set is feasible (an infeasible set certifies nothing)."""
    Bn = basis(q, nodes)
    A_ub = np.vstack([Bn, -Bn])
    b_ub = np.concatenate([upper, -np.asarray(lower)])
    bounds = [(0.0, 1.0)] * (q + 1)

    def extreme(c, sign):
        res = linprog(-sign * c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status == 2:
            return None
        return sign * -res.fun

    probe = extreme(np.zeros(q + 1), 1.0)
    if probe is None:
        return np.zeros(pieces, int), False
    M = restriction(q, pieces)
    ends = np.linspace(0, 1, pieces + 1)
    Bends = basis(q, ends)
    up_end = np.array([extreme(b, 1.0) for b in Bends])
    lo_end = np.array([extreme(b, -1.0) for b in Bends])
    out = np.zeros(pieces, int)
    for i in range(pieces):
        if max(up_end[i], up_end[i + 1]) <= alpha - SAFETY:
            if all(extreme(row, 1.0) <= alpha - SAFETY for row in M[i]):
                out[i] = 1
                continue
        if min(lo_end[i], lo_end[i + 1]) > alpha + SAFETY:
            if all(extreme(row, -1.0) > alpha + SAFETY for row in M[i]):
                out[i] = -1
    return out, True


def summary(decisions):
    d = np.asarray(decisions)
    acc, rej = float(np.mean(d == 1)), float(np.mean(d == -1))
    return dict(length=acc + rej, accept_length=acc, reject_length=rej, crossing=bool(acc > 0 and rej > 0))


def dkw_band(D_by_stratum, delta, gamma):
    """DKW (two-sided, simultaneous over delta) band for each stratum's P(D > delta); union over strata."""
    k1 = len(D_by_stratum)
    lo, hi = [], []
    for D in D_by_stratum:
        D = np.asarray(D)
        e = np.sqrt(np.log(2 * k1 / gamma) / (2 * len(D)))
        s = float(np.mean(D > delta))
        lo.append(max(0.0, s - e))
        hi.append(min(1.0, s + e))
    return np.array(lo), np.array(hi)


def curve(coefficients, r):
    return basis(len(coefficients) - 1, r) @ np.asarray(coefficients, float)

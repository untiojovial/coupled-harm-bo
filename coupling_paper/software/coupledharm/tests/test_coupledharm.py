import numpy as np
import pytest

import coupledharm as ch

# Two real curves from the phase-5 confirmatory analysis (P1, 12 strata x 100 episodes); expected values were
# computed with the frozen phase-5 code (phase5/band.py, D5-1 corrected).
REAL = [
    ([24, 24, 22, 22, 18, 17, 15, 14, 15, 11, 4, 0], dict(length=0.36, accept_length=0.048, reject_length=0.312)),
    ([16, 16, 19, 13, 17, 20, 11, 17, 12, 7, 7, 7], dict(length=0.0, accept_length=0.0, reject_length=0.0)),
]


@pytest.mark.parametrize("counts,expected", REAL)
def test_matches_frozen_phase5(counts, expected):
    cert = ch.BernsteinBand.from_counts(counts, 100, 0.05).certify(0.10)
    for k, v in expected.items():
        assert getattr(cert, k) == pytest.approx(v, abs=1e-12)


def test_threshold_of_a_real_crossing():
    cert = ch.BernsteinBand.from_counts(REAL[0][0], 100, 0.05).certify(0.10)
    r1, r2 = cert.threshold()
    assert r1 == pytest.approx(0.312) and r2 == pytest.approx(0.952)


def test_simultaneous_coverage_on_a_known_curve():
    rng = np.random.default_rng(0)
    q, n, gamma = 6, 80, 0.05
    a = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.03, 0.0])
    grid = np.linspace(0, 1, 401)
    truth = ch.basis(q, grid) @ a
    miss = 0
    for _ in range(2000):
        band = ch.BernsteinBand.from_counts(rng.binomial(n, a), n, gamma)
        lo, hi = band(grid)
        miss += np.any(lo > truth + 1e-12) or np.any(hi < truth - 1e-12)
    assert miss / 2000 <= gamma          # Proposition 1 (conservative: expect well below gamma)


def test_restriction_is_stochastic_and_bounds_the_polynomial():
    q, P = 7, 50
    M = ch.restriction(q, P)
    assert np.allclose(M.sum(2), 1) and (M >= -1e-15).all()
    rng = np.random.default_rng(1)
    c = rng.uniform(size=q + 1)
    for i in (0, 17, 49):
        r = np.linspace(i / P, (i + 1) / P, 101)
        vals = ch.basis(q, r) @ c
        rc = M[i] @ c
        assert vals.max() <= rc.max() + 1e-12 and vals.min() >= rc.min() - 1e-12


@pytest.mark.parametrize("q", [11, 26])
def test_min_stratum_size(q):
    nm = ch.min_stratum_size(q)
    zero = np.zeros(q + 1, int)
    assert ch.BernsteinBand.from_counts(zero, nm - 1).certify().accept_length == 0
    assert ch.BernsteinBand.from_counts(zero, nm).certify().accept_length == 1.0
    assert {11: 59, 26: 67}[q] == nm


def test_protected_acceptance_ceiling():
    rng = np.random.default_rng(2)
    nodes = np.array([0, .25, .5, .75, .9, 1.])
    cap = ch.acceptance_ceiling(len(nodes), 11)
    for _ in range(500):
        res = ch.protected_grid(nodes, np.zeros(6), rng.uniform(0, 0.1, 6), 0.10, 11)
        assert res["accept_length"] <= cap + 1e-12


def test_lp_dominates_protected_grid():
    rng = np.random.default_rng(3)
    q, P = 11, 100
    nodes = np.linspace(0, 1, 12)
    for _ in range(4):
        a = rng.uniform(0, 0.25, q + 1)
        lo, hi = ch.node_bounds(rng.binomial(100, ch.basis(q, nodes) @ a), 100)
        cert, ok = ch.lp_grid(nodes, lo, hi, 0.10, q, pieces=P)
        prot = ch.protected_grid(nodes, lo, hi, 0.10, q)
        assert ok
        for i in range(P):
            a_, b_ = i / P, (i + 1) / P
            if any(s <= a_ and b_ <= t for s, t in prot["accept_intervals"]):
                assert cert.decisions[i] == 1
            if any(s <= a_ and b_ <= t for s, t in prot["reject_intervals"]):
                assert cert.decisions[i] == -1


def test_endpoint_report_flags_a_shadowing_flip():
    rng = np.random.default_rng(4)
    n = 400
    ca = rng.uniform(0, 0.02, n)
    ca_ind = rng.uniform(0, 0.02, n)            # A on an independent world: pure evaluation noise
    rep = ch.endpoint_report(ca, ca_ind, ca, delta=0.005, cost_a_indep=ca_ind, overlap=np.ones(n))
    assert rep["shared"]["harm"] == 0 and rep["shared"]["decision"] == "accept"
    assert rep["independent"]["decision"] == "reject" and rep["certified_flip"]
    assert rep["placebo_independent"]["exceeds_alpha"]
    assert abs(rep["shared"]["probability_of_improvement"] - 0.5) < 1e-12


def test_mask_and_plan():
    rng = np.random.default_rng(5)
    m = ch.stratum_mask(11, 4, rng)
    assert m.shape == (12,) and m[:11].sum() == 4 and m[11]
    p = ch.plan(26, 1200)
    assert p["per_stratum"] == 44 and not p["can_accept"] and p["min_budget"] == 27 * 67

"""Shared machinery for the exploratory coupling pilot that preceded phase 1 (see FASE1_INFORME.md).

Everything here reuses the archived policies unchanged (AdaptiveTransfer from
the reference snapshot) and the task law of experiments/paired.py. New pieces:
  * a declared heterogeneous task law ("decoy" and "het"),
  * candidate-indexed noise fields that can be coupled across arms,
  * divergence time of the two policies on a common history,
  * a posterior paired-rollout gate (PRG) that estimates E[D | H] and
    P(D > delta | H) by simulating worlds from explicit GP world models.
"""
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

BASE = Path(__file__).resolve().parents[3]   # repository root (coupling_paper/phase1/pilot/lab.py)
sys.path.insert(0, str(BASE / "reference"))
sys.path.insert(0, str(BASE / "experiments"))

from axisforge_bo.models import ExactGP, StationaryKernel  # noqa: E402
from research_grasping.contextual_transfer.model import AdaptiveTransfer, Source  # noqa: E402
from research_grasping.contextual_transfer.baselines import FixedICM  # noqa: E402
import paired  # noqa: E402

LENGTH, NOISE_SD = 0.16, 0.025
GRID = np.linspace(0, 1, 51)[:, None]
SOURCE_PRIOR = paired.hill(GRID[:, 0], .27, .14)
ARCHIVE = np.arange(0, len(GRID), 4)
SOURCE = Source("history", np.array([0.]), GRID[ARCHIVE], SOURCE_PRIOR[ARCHIVE], 0.)


def make_task(seed, law="hill", noise_sd=NOISE_SD):
    """Return truth, noise field and random order. law='hill' matches paired.task exactly
    when noise_sd equals the archived 0.025 (same rng call order)."""
    rng = np.random.default_rng(seed)
    s = GRID[:, 0]
    if law == "het":
        law = "hill" if rng.uniform() < 0.5 else "decoy"
    if law == "hill":
        center = rng.choice([.27, .72], p=[.7, .3]) + rng.normal(0, .05)
        truth = paired.hill(s, center, rng.uniform(.08, .20))
    elif law == "decoy":
        # A moderately good optimum where the source says, the global one elsewhere.
        height = rng.uniform(.5, .9)
        decoy = paired.hill(s, .27 + rng.normal(0, .03), rng.uniform(.08, .14))
        truth = height * decoy + paired.hill(s, rng.uniform(.55, .95), rng.uniform(.06, .12))
        truth = truth / truth.max()
    else:
        raise ValueError(law)
    noise = rng.normal(0, 1, len(GRID))  # unit field, scaled below
    order = rng.permutation(len(GRID))
    return dict(truth=truth, noise=noise_sd * noise, order=order, law=law, noise_sd=noise_sd)


ICM_CORRELATION = 0.5


def new_policy(kind):
    """local: GP-EI; transfer: archived prequential mixture; icm: archived fixed ICM."""
    if kind == "icm":
        return FixedICM([SOURCE], noise=NOISE_SD ** 2, length_scale=LENGTH, correlation=ICM_CORRELATION)
    return AdaptiveTransfer([0.], [SOURCE] if kind == "transfer" else [], target_time=1., dimension=1,
                            length_scale=LENGTH, noise_variance=NOISE_SD ** 2)


def propose(model, selected):
    values = model.acquisition(GRID)
    values[selected] = -np.inf
    return int(np.argmax(values))


def continue_policy(model, selected, measured, budget):
    """Advance a policy in place from its current history until the budget."""
    selected = list(selected)
    while len(selected) < budget:
        i = propose(model, selected)
        model.observe(GRID[i], measured[i])
        selected.append(i)
    return selected


def start(kind, history, measured):
    model = new_policy(kind)
    for i in history:
        model.observe(GRID[i], measured[i])
    return model


def cost(indices, truth):
    regret = np.minimum.accumulate(truth.max() - truth[np.asarray(indices)])
    return float(regret[3:].mean())


def paired_episode(truth, measured, prefix, budget=10, arm="transfer"):
    """Local policy and one transfer arm from a common prefix: indices, costs and
    divergence step tau (0-based position of the first differing query; budget if none)."""
    a = continue_policy(start("local", prefix, measured), prefix, measured, budget)
    b = continue_policy(start(arm, prefix, measured), prefix, measured, budget)
    tau = next((t for t in range(len(prefix), budget) if a[t] != b[t]), budget)
    return dict(local=a, transfer=b, tau=tau,
                c0=cost(a, truth), c1=cost(b, truth))


def discrepancy(history, measured):
    mean, _ = SOURCE_GP.predict(GRID[history])
    return float(np.mean(np.abs(measured[history] - mean)))


SOURCE_GP = ExactGP(StationaryKernel(LENGTH), noise_variance=NOISE_SD ** 2).fit(GRID[ARCHIVE], SOURCE_PRIOR[ARCHIVE])
SOURCE_MEAN = SOURCE_GP.predict(GRID)[0]


def _gauss_logpdf(r, cov):
    sign, logdet = np.linalg.slogdet(cov)
    return float(-0.5 * (r @ np.linalg.solve(cov, r) + logdet + len(r) * np.log(2 * np.pi)))


def world_models(history, y):
    """The two arms' own Bayesian world models for the target given the decision-time history.
    m0: local GP prior f ~ GP(0, k) | H.
    m1: fixed-ICM joint GP | (source archive, H), correlation 0.5.
    Returns (posterior mean on grid, posterior covariance, log p(y_H | archive))."""
    xh = GRID[history]
    kern = StationaryKernel(LENGTH)
    local = ExactGP(kern, noise_variance=NOISE_SD ** 2).fit(xh, y)
    m0 = (*local.predict_joint(GRID), _gauss_logpdf(y, kern(xh, xh) + NOISE_SD ** 2 * np.eye(len(y))))
    icm = FixedICM([SOURCE], noise=NOISE_SD ** 2, length_scale=LENGTH, correlation=ICM_CORRELATION)
    target_x = np.column_stack((xh, np.ones(len(y))))
    prior_mean, prior_cov = icm.model.predict_joint(target_x)  # conditioned on archive only
    for i, value in zip(history, y):
        icm.observe(GRID[i], value)
    mean, cov = icm.model.predict_joint(np.column_stack((GRID, np.ones(len(GRID)))))
    m1 = (mean, cov, _gauss_logpdf(y - prior_mean, prior_cov + NOISE_SD ** 2 * np.eye(len(y))))
    return [m0, m1]


def sample_paths(mean, cov, n, rng):
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    root = vecs * np.sqrt(np.clip(vals, 0, None))
    return mean + rng.normal(size=(n, len(mean))) @ root.T


def rollout_gate(history, measured, budget, rng, samples=48, delta=0.01, arm="icm"):
    """Posterior paired-rollout estimates at a decision time with common history.

    For each world model, sample (f, noise field) jointly, continue both archived
    policies from their exact decision-time states on the same simulated world
    (pathwise coupling), and record D = C1 - C0 under the sampled f.
    """
    history = list(history)
    y = measured[history]
    states = {k: start(k, history, measured) for k in ("local", arm)}
    result = {}
    lml = []
    for name, (mean, cov, logml) in zip(("m0", "m1"), world_models(history, y)):
        paths = sample_paths(mean, cov, samples, rng)
        diffs = []
        for f in paths:
            sim = f + rng.normal(0, NOISE_SD, len(GRID))
            sim[history] = y  # the observed past is fixed
            c = {}
            for kind in ("local", arm):
                idx = continue_policy(copy.deepcopy(states[kind]), history, sim, budget)
                c[kind] = cost(idx, f)
            diffs.append(c[arm] - c["local"])
        diffs = np.array(diffs)
        result[name] = dict(mean=float(diffs.mean()), harm=float(np.mean(diffs > delta)),
                            se=float(diffs.std(ddof=1) / np.sqrt(samples)))
        lml.append(logml)
    w = np.exp(np.array(lml) - logsumexp(lml))
    result["w_m1"] = float(w[1])
    result["bayes_mean"] = float(w[0] * result["m0"]["mean"] + w[1] * result["m1"]["mean"])
    result["bayes_harm"] = float(w[0] * result["m0"]["harm"] + w[1] * result["m1"]["harm"])
    result["robust_mean"] = max(result["m0"]["mean"], result["m1"]["mean"])
    return result


def bootstrap(diff, seed=609, reps=5000):
    diff = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(diff), (reps, len(diff)))
    return [float(v) for v in np.quantile(diff[idx].mean(1), [.025, .975])]

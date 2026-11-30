"""Phase-5c policy variants built on the frozen phase-3 policies (PROTOCOL5C.md section 4).

EI    local, transfer (mixture), icm (ICM 0.5): the frozen objects of study/episodes.Policies, unchanged.
pibo  piBO (Hvarfner et al., ICLR 2022, arXiv:2204.11051) on the local GP-EI:
      acquisition EI(x) * pi(x) ** (beta / n), with
        pi    Gaussian over the normalised grid, centred at the source's best configuration
              (argmax of the source mean table), standard deviation 0.25 per coordinate (25 % of the domain,
              the paper's default);
        beta  = N / 10 with N the total budget (the paper's default);
        n     = number of observations made so far (3 after the prefix).
      As n grows the prior is flattened and piBO approaches the local GP-EI: a published 'safe' transfer
      design whose convergence does not depend on the prior.
UCB   local, transfer, icm with the archived models and the acquisition replaced by mu + KAPPA * sd:
      local and icm on the model's predictive distribution; the mixture as weights @ (mu_j + KAPPA * sd_j),
      the same mixing rule as the archived mixture EI (weights @ EI_j). KAPPA = 2 is fixed a priori.
Budget is a parameter: 15 (frozen phase-3 value) or 30.
"""
import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import common as C            # noqa: E402  (frozen)
import episodes as E          # noqa: E402  (frozen)

GRID = E.GRID
KAPPA = 2.0
PIBO_SD = 0.25
PIBO_BETA_FRACTION = 0.1


class UCB:
    """Archived model with the acquisition replaced by an upper confidence bound."""

    def __init__(self, model):
        self.m = model

    def observe(self, x, y):
        self.m.observe(x, y)

    def acquisition(self, X):
        if hasattr(self.m, "components"):                     # AdaptiveTransfer (local or mixture)
            means, var = self.m.components(X)
            return self.m.weights @ (means + KAPPA * np.sqrt(np.maximum(var, 0.0)))
        mean, var = self.m.model.predict(np.column_stack((X, np.full(len(X), self.m.task))))   # FixedICM
        return mean + KAPPA * np.sqrt(np.maximum(var, 0.0))


class PiBO:
    """Local GP-EI multiplied by a decaying prior over the location of the optimum."""

    def __init__(self, model, log_prior, beta):
        self.m, self.log_prior, self.beta, self.n = model, log_prior, beta, 0

    def observe(self, x, y):
        self.m.observe(x, y)
        self.n += 1

    def acquisition(self, X):
        return self.m.acquisition(X) * np.exp(self.log_prior * self.beta / self.n)


CONDITIONS = {
    "ei15": dict(budget=15, acquisition="EI", arms=("local", "transfer", "icm", "pibo")),
    "ucb15": dict(budget=15, acquisition="UCB", arms=("local", "transfer", "icm")),
    "ei30": dict(budget=30, acquisition="EI", arms=("local", "transfer", "icm", "pibo")),
}


class Policies5c:
    """Prototypes per condition for one (target, source) pair. 'local' is A and the placebo arm."""

    def __init__(self, U_source):
        self.base = E.Policies(U_source)
        self.mu, self.sd = self.base.mu, self.base.sd
        f_src = U_source.mean(1)
        centre = GRID[int(np.argmax(f_src))]
        self.pibo_centre = centre.tolist()
        log_prior = -np.sum((GRID - centre) ** 2, axis=1) / (2 * PIBO_SD ** 2)
        self.proto = {}
        for cond, spec in CONDITIONS.items():
            protos = {}
            for arm in spec["arms"]:
                if arm == "pibo":
                    protos[arm] = PiBO(copy.deepcopy(self.base.proto["local"]), log_prior,
                                       PIBO_BETA_FRACTION * spec["budget"])
                elif spec["acquisition"] == "UCB":
                    protos[arm] = UCB(copy.deepcopy(self.base.proto[arm]))
                else:
                    protos[arm] = self.base.proto[arm]
            self.proto[cond] = protos

    def run(self, cond, arm, obs, prefix):
        """Same loop as the frozen Policies.run, with the condition's budget."""
        model = copy.deepcopy(self.proto[cond][arm])
        z = (obs - self.mu) / self.sd
        selected = list(prefix)
        for i in selected:
            model.observe(GRID[i], z[i])
        budget = CONDITIONS[cond]["budget"]
        while len(selected) < budget:
            a = model.acquisition(GRID)
            a[selected] = -np.inf
            i = int(np.argmax(a))
            model.observe(GRID[i], z[i])
            selected.append(i)
        return selected


def cost(indices, f):
    """Frozen phase-3 cost (mean simple regret of f from query 4 to the end of the budget)."""
    regret = np.minimum.accumulate(f.max() - f[np.asarray(indices)])
    return float(regret[C.PREFIX:].mean())

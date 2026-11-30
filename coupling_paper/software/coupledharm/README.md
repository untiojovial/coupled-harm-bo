# coupledharm

When you compare a transfer (or any challenger) optimiser **B** with a local optimiser **A** by simulation, the
probability that B does worse than A — the "negative transfer rate" — depends on whether the two runs share
their noise. Shared seeds, splits and observation noise put them in the **same world** (coupling ρ = 1); fresh
draws put them in **independent worlds** (ρ = 0). Mean differences do not care. Harm probabilities do, and for
methods that fall back to the local optimiser the decision "is transfer acceptable at risk α?" can flip.

`coupledharm` implements the tools of the accompanying paper:

| Function | What it does | Paper |
|---|---|---|
| `endpoint_report` | Harm, PoI and mean difference at ρ = 0 and ρ = 1 with simultaneous Clopper–Pearson intervals; certified flip; placebo check | reporting checklist |
| `BernsteinBand.from_counts(...).certify(α)` | Simultaneous band for the whole curve h(ρ), ρ ∈ [0, 1], from stratified runs; certified accept/reject sets; certified coupling threshold | Prop. 1, Cor. 5 |
| `lp_grid` | The same certification from a grid of directly simulated ρ values, with the degree-q structure enforced by linear programming | Prop. 3 |
| `protected_grid` | Node intervals plus the inter-node bound (valid, but weak; included for comparison) | Prop. 2 |
| `min_stratum_size`, `acceptance_ceiling`, `plan` | Budget planning: minimum runs per stratum, the ceiling of grid-based certification | Props. 2, 4 |
| `stratum_mask` | Draws the kept-revelation mask of a stratum | Lemma 0 |

## Install and test

```bash
pip install -e ".[test]"
```

```bash
pytest -q
```

## Reporting checklist

Report all of the following when you claim that a transfer method does or does not cause negative transfer:

1. **The coupling.** Which random elements A and B share (seeds, data splits, observation noise, initial
   design). "Independent seeds" and "same seeds" are different estimands.
2. **Harm at both endpoints**, ρ = 0 and ρ = 1, with intervals (`endpoint_report`).
3. **The placebo:** A against itself on an independent world. If it already exceeds α, independent-world harm is
   dominated by evaluation noise.
4. **Shadowing:** the fraction of B's queries that A also makes in the same world. High overlap predicts
   coupling-dependent harm.
5. **Coupling-invariant metrics** alongside: mean difference and probability of improvement (ties ½).
6. **If the endpoints disagree**, certify where in [0, 1] the decision changes: Bernstein band from stratified
   runs, or `lp_grid` from a grid you already have.

## Minimal example

```python
import numpy as np
import coupledharm as ch

# harmful runs out of 100 in each stratum k = 0..11 (k = number of B's revelations that keep A's world)
counts = [24, 24, 22, 22, 18, 17, 15, 14, 15, 11, 4, 0]
cert = ch.BernsteinBand.from_counts(counts, n=100, gamma=0.05).certify(alpha=0.10)
print(cert.reject_intervals, cert.accept_intervals, cert.threshold())
# reject on [0, 0.312], accept on [0.952, 1]: the decision changes inside (0.312, 0.952)

print(ch.plan(q=11, budget=1200))   # 100 runs per stratum; at least 59 needed to accept anything
```

## Producing stratum data with your optimiser

For each base world (shared prefix, reference noise field x, fresh field z):

1. Run A on x.
2. For stratum k, draw `mask = stratum_mask(q, k, rng)` and run B on a world that answers B's s-th new query
   (after the shared prefix) with x if `mask[s]` and with z otherwise.
3. Harm is `cost_B - cost_A > delta`.

With a budget of T queries and a shared prefix of p, q = T − p − 1.

## Status

Research code accompanying a manuscript submitted to the Journal of Machine Learning Research. Licensed under
the Apache License, Version 2.0 (see `LICENSE` in this directory and `NOTICE` at the root of the repository).

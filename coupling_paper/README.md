# Coupling-dependent harm in Bayesian optimization: studies

Material of the paper *Is Transfer Safe? It Depends on the Coupling: Certified Harm Curves for Comparing Adaptive
Optimizers*. Installation and the overview of the repository are in the [top-level README](../README.md).

## Phases

| Phase | Content | Protocol | Code | Results | Report |
|---|---|---|---|---|---|
| 1 | Exact verification of the theory and exploratory pilot | — | `phase1/` | `phase1/results/` | [FASE1_INFORME.md](FASE1_INFORME.md) |
| 2 | Corpus of real data sets | [CORPUS.md](phase2/CORPUS.md) | `phase2/` | `phase2/results/` | — |
| 3 | Study 1: decision flips in real hyperparameter optimization (panels P1, P2, P3) | [PROTOCOL.md](PROTOCOL.md) | `study/` | `results/confirmatory/` | [FASE3_RESULTADOS.md](FASE3_RESULTADOS.md) |
| 4 | Study 2: synthetic suite, RGPE and global-split world | [PROTOCOL4.md](PROTOCOL4.md) | `phase4/` | `results/phase4/` | [FASE4_RESULTADOS.md](FASE4_RESULTADOS.md) |
| 5 | Study 3: certification (Bernstein band against grids) | [PROTOCOL5.md](PROTOCOL5.md) | `phase5/` | `results/phase5/` | [FASE5_RESULTADOS.md](FASE5_RESULTADOS.md) |
| 5c | Study 4: independent evaluation bench, UCB, budget 30 and πBO | [PROTOCOL5C.md](PROTOCOL5C.md) | `phase5c/` | `results/phase5c/` | [FASE5C_RESULTADOS.md](FASE5C_RESULTADOS.md) |

Deviations from the frozen protocols: [DEVIATIONS.md](DEVIATIONS.md). There is one (D5-1), and it does not affect
any result on real data.

## Other directories

| Path | Content |
|---|---|
| `software/coupledharm/` | Python package with the methods of the paper ([README](software/coupledharm/README.md)) |
| `manuscript/jmlr/figures/` | Script that regenerates the figures of the paper from `results/`, with the figures and the plotted numbers |
| `manuscript/jmlr/checks/` | Script that checks the numbers quoted in the paper against `results/` |
| `manuscript/checks/` | Numerical checks of the certification propositions (output in `results/manuscript/`) |
| `phase1/pilot/` | Inputs and generator of the exploratory pilot (checksums in `phase1/pilot/results/SHA256SUMS`) |
| `exploratory/` | Exploratory diagnostics of study 1, labelled as such in its report |

`phase1/conditional_bounds.py` is frozen. Its default path to the pilot predates the move of the pilot to
`phase1/pilot/`, so run it through `phase1/run_conditional_bounds.py`, which only redirects that path.

## Notes on the frozen material

- The protocols (`PROTOCOL*.md`) and the files listed in `study/FROZEN_CODE.sha256`,
  `phase4/FROZEN_CODE4.sha256`, `phase5/FROZEN_CODE5.sha256` and `phase5c/FROZEN_CODE5C.sha256` are published
  unchanged. Some of them mention internal review notes that are not part of this repository; for example, the
  three fixed example trees of study 3 and the global-split world of study 2 originated in an internal
  methodological review.
- The reports (`FASE*`) record the results of each study and are written in Spanish. Exploratory analyses are
  labelled as such and kept separate from the confirmatory ones.

## Licence

Code under the Apache License 2.0 ([LICENSE](../LICENSE)); documentation, protocols, reports, figures and result
files under CC BY 4.0 ([LICENSE-CC-BY-4.0.md](../LICENSE-CC-BY-4.0.md)). See [NOTICE](../NOTICE).

# coupled-harm-bo

Code, preregistered protocols and results for the paper

> **Is Transfer Safe? It Depends on the Coupling: Certified Harm Curves for Comparing Adaptive Optimizers**
> Eduardo Pérez González. Manuscript submitted to the *Journal of Machine Learning Research* (under review).

Transfer methods for Bayesian optimization are judged by how often they do worse than a local optimizer. The
paper shows that this negative-transfer rate depends on how the evaluator couples the random elements of the
two runs (shared or independent seeds, data splits and noise). Under per-configuration noise refresh, the harm
curve is a Bernstein polynomial in the coupling level, which makes simultaneous certification over all couplings
possible. Four preregistered studies on 226 real hyperparameter-optimization data sets and a synthetic suite
measure the effect and evaluate the certification tools.

## Repository layout

| Path | Content |
|---|---|
| [`coupling_paper/`](coupling_paper/README.md) | Everything specific to the paper: frozen protocols, code of each study, results, reports and the `coupledharm` package |
| [`coupling_paper/software/coupledharm/`](coupling_paper/software/coupledharm/README.md) | Python package implementing the methods of the paper (Bernstein band, LP and protected grids, planning, endpoint report) |
| [`reference/`](reference/README.md) | Gaussian-process and transfer-policy implementations used by the studies (byte-identical snapshot, Apache 2.0) |
| `experiments/paired.py` | Task law of the exploratory pilot that preceded the studies (used only by `coupling_paper/phase1/pilot/`) |

The relative layout is part of the frozen code (paths such as `reference/` and `coupling_paper/phase1` are
resolved from the repository root), so keep the directories where they are.

## Installation

Python 3.12 on Linux x86-64 was used for every run. The results were produced with the versions pinned in
[`requirements.txt`](requirements.txt).

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/pip install -e coupling_paper/software/coupledharm
```

Activate the environment (some run scripts call `python` directly) and use one thread per numerical library, as in
the original runs:

```bash
source .venv/bin/activate
```

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Quick checks

From `coupling_paper/`:

| What | Command |
|---|---|
| Frozen code is unchanged | `sha256sum -c study/FROZEN_CODE.sha256 phase4/FROZEN_CODE4.sha256 phase5/FROZEN_CODE5.sha256 phase5c/FROZEN_CODE5C.sha256` |
| Package tests (they reproduce the frozen analysis on real curves) | `cd software/coupledharm && python -m pytest -q` |
| Numbers quoted in the paper against the result files | `python manuscript/jmlr/checks/check_numbers.py` |
| Regenerate the five figures of the paper | `python manuscript/jmlr/figures/make_figures.py` |
| Numerical checks of the certification propositions | `python manuscript/checks/verify_propositions.py /tmp/verify_propositions.json` |

## Reproducing the studies

Each study has a run script that regenerates its results from scratch. Outputs that already exist are skipped,
so run a script on a copy of the repository without the corresponding `results/` subdirectory to recompute it.

| Study | Protocol | Run | Results | Report |
|---|---|---|---|---|
| Real data corpus | [`phase2/CORPUS.md`](coupling_paper/phase2/CORPUS.md) | `python phase2/corpus.py --cache CACHE` (and `--task regression`) | `phase2/results/` | — |
| 1. Decision flips in real data | [`PROTOCOL.md`](coupling_paper/PROTOCOL.md) | `bash study/run_confirmatory.sh PYTHON CACHE` | `results/confirmatory/` | [`FASE3_RESULTADOS.md`](coupling_paper/FASE3_RESULTADOS.md) |
| 2. Synthetic suite, RGPE, global-split world | [`PROTOCOL4.md`](coupling_paper/PROTOCOL4.md) | `bash phase4/run_phase4.sh PYTHON` | `results/phase4/` | [`FASE4_RESULTADOS.md`](coupling_paper/FASE4_RESULTADOS.md) |
| 3. Certification | [`PROTOCOL5.md`](coupling_paper/PROTOCOL5.md) | `bash phase5/run_phase5.sh` | `results/phase5/` | [`FASE5_RESULTADOS.md`](coupling_paper/FASE5_RESULTADOS.md) |
| 4. Independent bench, UCB, budget 30, πBO | [`PROTOCOL5C.md`](coupling_paper/PROTOCOL5C.md) | `bash phase5c/run_phase5c.sh PYTHON CACHE` | `results/phase5c/` | [`FASE5C_RESULTADOS.md`](coupling_paper/FASE5C_RESULTADOS.md) |

Commands run from `coupling_paper/`. `PYTHON` is the interpreter of the environment above and `CACHE` the
directory where the corpus builder stores the downloaded data sets. The data sets come from OpenML and PMLB,
are not redistributed here, and are verified against the checksums in the manifests of `phase2/results/`. The
preliminary exact verifications of the theory are in `phase1/` ([`FASE1_INFORME.md`](coupling_paper/FASE1_INFORME.md)).
The runs took about a day of wall-clock time on four cores in total.

## Preregistration

Each study was specified in a protocol frozen before its confirmatory data were generated, and the code that
implements it was frozen at the same time; its SHA-256 hashes are in the `FROZEN_CODE*.sha256` files and are
checked by the run scripts. The only deviation from a frozen protocol is documented in
[`DEVIATIONS.md`](coupling_paper/DEVIATIONS.md). The protocols and the frozen code are published exactly as they
were frozen, which is why a few of them refer to internal working documents that are not part of this
repository. This repository is a clean copy without the development history; the timestamped commits of each
freeze are kept in the development repository and can be made available to the editors on request.

The protocols and reports are written in Spanish; the paper, the code and its documentation are in English.

## Licence

- Code: Apache License 2.0 ([`LICENSE`](LICENSE)).
- Documentation, protocols, reports, figures and result files: Creative Commons Attribution 4.0
  ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).

See [`NOTICE`](NOTICE) for details and third-party material.

## Citation

If you use this material, please cite the paper (see [`CITATION.cff`](CITATION.cff)). The reference will be
updated when the paper is published.

# Is Anthropic's ECI growth accelerating?

An explained, executable Jupyter notebook on **faster-than-linear ECI growth**: Bayesian posterior probabilities, Bayes factors, directional p-values, and an exact-transition stochastic differential equation analysis.

**[Read the notebook](metr_eci_growth.ipynb)** · [View with nbviewer](https://nbviewer.org/github/Nathan-Barnard/metr-eci-growth/blob/main/metr_eci_growth.ipynb) · [Download the HTML reading copy](metr_eci_growth.html)

![Anthropic public ECI frontier](figures/02-raw-frontier-data.png)

## The question and the null

The main null allows **one slope before 7 October 2025 and another constant slope afterward**, with a continuous ECI path. The alternative allows the post-break pace to continue accelerating. These are not tests against one unchanged slope throughout the whole sample.

Under an exponential mapping from ECI to a productivity or capability index, a rising ECI slope means a rising exponential growth rate. A one-time move to a steeper straight ECI line changes the exponential growth rate once, without establishing continued acceleration.

## What is included

- The recovered threshold/background Bayesian table, with its prior and model meaning explained.
- Recalculated direct Bayesian comparisons and one-sided p-values for the same 12 Anthropic frontier releases, using October and November score vintages, plus the earlier 20-release comparison.
- A new Bayesian SDE extension using exact Gaussian transition densities at irregular release intervals, following the time-change and transition-likelihood approach in [Erdil, Besiroglu & Ho (2024)](https://arxiv.org/abs/2405.10494).
- Eight clear plots, sample and result tables, parameter intervals, prior sensitivity, posterior predictive checks, and innovation diagnostics.
- Public data extracts, executable analysis code, saved posterior draws, and a locked Python environment.

The SDE models a reduced-form ECI time trend. It does not estimate the paper's Jones-law production parameters or implement its separate Feller model. The library search and choice of SciPy and dynesty are documented in [library choices](docs/LIBRARIES.md).

## Main November-score comparisons

| Analysis | Bayes factor: accelerating / constant post-break pace | Posterior acceleration, equal A/L prior odds | One-sided p |
|---|---:|---:|---:|
| Independent release errors | 0.731 | 42.2% | 0.977 |
| Time-changed Gaussian diffusion | about 0.40 | about 28.7% | 0.815 |
| Constant Gaussian diffusion | about 0.39 | about 28.0% | 0.897 |

All these comparisons allow the initial slope change. The percentages condition on acceleration versus constant pace. Including deceleration as a third model changes the probability: with prior weights 50% constant, 25% accelerating and 25% decelerating, the primary SDE gives about 11.0% acceleration. These proper priors are modeling choices, not a prior-free answer.

The richer recovered threshold/background model asks a different question: its 66.7% prior on threshold-related compounding becomes 50.4%, with Bayes factor 0.509. It permits unrelated background dynamics, and no p-value for that exact model is supplied.

The public data give a modest update against continuing acceleration under these models. Results are sensitive to score vintage, parameter priors and noise structure. The p-values are first-order asymptotic approximations with a small selected sample. No causal or future-growth probability follows from these historical fits.

## Run it

Python 3.13 was used for the delivered version. From the repository root on macOS/Linux:

```sh
sh scripts/setup.sh
.venv/bin/python scripts/execute_notebook.py
.venv/bin/python scripts/validate.py
```

For Windows, create a virtual environment with `python -m venv .venv`, install `requirements-lock.txt`, and use `.venv\Scripts\python.exe` for the Python commands.

The notebook executes all small calculations and plots using the included SDE fits. To rerun the nested sampling and its independent quadrature check:

```sh
.venv/bin/python scripts/run_sde.py --workers 2
.venv/bin/python scripts/check_sde_quadrature.py
.venv/bin/python scripts/execute_notebook.py
```

Alternatively, set `REFIT_SDE = True` in the notebook. SDE caches are keyed to model code, input data, software and numerical settings. The notebook rejects changed model inputs or fitted outputs unless the fits are regenerated. The original large structural sampler is not included; its saved nine-family marginal likelihoods are transparent inputs for the recovered table.

## Provenance and checks

The frozen [data description](data/README.md) distinguishes release rosters, score vintages and fitted-model outputs. Data are attributed to [Epoch AI](https://epoch.ai/eci), with the frontier roster from [METR](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/). No private chat transcripts or live research documents are included.

The notebook ran top to bottom in a fresh kernel. Historical tables reproduce. Independent transition calculations and simulated covariance checks agree with the SDE likelihood; SciPy quadrature and dynesty agree within their numerical uncertainty. See [validation results](results/validation.json) and [software attribution](docs/ATTRIBUTION.md).

Prepared 4 December 2026; the data remain frozen at the stated October/November vintages.

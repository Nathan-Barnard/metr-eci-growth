# Is Anthropic's capability growth accelerating?

[Read the notebook](metr_eci_growth.ipynb) · [View with nbviewer](https://nbviewer.org/github/Nathan-Barnard/metr-eci-growth/blob/main/metr_eci_growth.ipynb) · [Download HTML](metr_eci_growth.html)

The question is whether Anthropic's pace of progress keeps rising after allowing one initial slope change. The notebook compares public ECI scores with 16 AECI observations recovered from METR's report, including seven internal snapshots. It starts with a short Jones model of recursive self-improvement, then reports Bayesian probabilities, Bayes factors and one-sided p-values.

The null allows one slope before 7 October 2025 and another constant slope afterward. The alternative allows continuing acceleration after the break. Under an exponential mapping from ECI to capability, a rising ECI slope means a rising proportional growth rate.

![METR AECI observations](figures/09-metr-chart-observations.png)

Public ECI favors constant post-break pace under the fitted models. For METR's AECI observations, the primary SDE comparison leaves the odds close to the prior and is sensitive to small changes in the recovered dates. The two sources use different score calibrations and observation dates, so they are fitted separately. The report's approximately 1.9-fold increase in slope does not by itself establish continued acceleration.

The notebook contains the full result tables, including the separate threshold/background model. Its SDE uses Gaussian transition densities at the actual observation intervals, following [Erdil, Besiroglu and Ho](https://arxiv.org/abs/2405.10494). Priors, alternative noise assumptions and numerical checks accompany the estimates.

## Run the analysis

From the repository root on macOS or Linux:

```sh
sh scripts/setup.sh
.venv/bin/python scripts/execute_notebook.py
.venv/bin/python scripts/validate.py
```

On Windows, create an environment with `python -m venv .venv`, install `requirements-lock.txt`, and use `.venv\Scripts\python.exe` for the Python commands. The locked environment uses Python 3.13.

Ordinary execution recalculates the regressions and plots using saved SDE posterior draws. To repeat the Bayesian fitting and numerical integration check:

```sh
.venv/bin/python scripts/run_sde.py --workers 2
.venv/bin/python scripts/check_sde_quadrature.py
.venv/bin/python scripts/check_chart_precision.py
.venv/bin/python scripts/execute_notebook.py
```

Setting `REFIT_SDE = True` in the notebook also runs the SDE fits. Cached fits are checked against their inputs and model code. The threshold/background table uses saved marginal likelihoods; its original sampler is not included.

To reproduce the chart extraction from METR's published image:

```sh
.venv/bin/python scripts/recover_metr_chart.py
```

This downloads the image, checks its hash, extracts filled marker centers and checks the reconstructed slope ratio. An existing image can be supplied with `--image PATH`.

[Data definitions](data/README.md) · [Numerical libraries](docs/LIBRARIES.md) · [Attribution](docs/ATTRIBUTION.md)

# Numerical libraries

The SDE has closed-form Gaussian transitions. Evaluating them directly avoids the discretization error of a numerical SDE solver.

| Library | Use |
|---|---|
| [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html) | Gaussian densities, optimization, tail probabilities and quadrature. |
| [SciPy qmc_quad](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.qmc_quad.html) | Independent randomized integration of marginal likelihoods. |
| [dynesty](https://dynesty.readthedocs.io/en/stable/) | Nested sampling for posterior draws and marginal likelihoods. |
| [statsmodels](https://www.statsmodels.org/) | Linear-model fitting in the regression code. |
| [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/) and [Matplotlib](https://matplotlib.org/) | Arrays, tables and figures. |
| [Pillow](https://pillow.readthedocs.io/) and SciPy ndimage | Marker extraction from the METR chart. |
| [Jupyter](https://jupyter.org/) | Notebook execution and HTML export. |

[PyMC EulerMaruyama](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.EulerMaruyama.html), [Diffrax](https://docs.kidger.site/diffrax/) and [PyMLE](https://github.com/jkirkby3/pymle) support numerical diffusion models. The analytic transitions here make their discretization or approximate-density machinery unnecessary. The model code specifies the drift, clock and priors; standard libraries perform inference.

The SDE follows the Gaussian time-change and transition-density approach in [Erdil, Besiroglu and Ho, §§4.3.1 and 4.4](https://arxiv.org/abs/2405.10494). Research-input elasticities and the paper's separate Feller specification are outside this score-trend model.

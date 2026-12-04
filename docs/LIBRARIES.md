# Library choices

The library search covered exact transition likelihoods, numerical SDE solvers, Bayesian evidence calculation and notebook execution. The implemented models have analytic Gaussian transitions, so their likelihoods do not require a time-discretization solver.

| Library | Relevant capability | Decision |
|---|---|---|
| [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html) | Normal transition densities, optimization, special functions and quadrature | Used for the exact likelihood, maximum likelihood fits, tail probabilities and deterministic legacy integrations. |
| [SciPy qmc_quad](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.qmc_quad.html) | Randomized quasi-Monte Carlo integration with an integration-error estimate | Used as an independent check of the new SDE marginal likelihoods. |
| [dynesty](https://dynesty.readthedocs.io/en/stable/) | Established nested sampling for posterior draws and marginal likelihoods | Used for SDE inference, with two independent runs per fit. |
| [PyMC EulerMaruyama](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.EulerMaruyama.html) | Discretized SDE distribution inside a Bayesian model | Considered; exact transitions avoid discretization and a latent time grid in this problem. |
| [Diffrax](https://docs.kidger.site/diffrax/) | JAX ODE/SDE numerical solvers | Considered; useful for non-analytic extensions but not needed for these closed-form transitions. |
| [PyMLE](https://github.com/jkirkby3/pymle) | Diffusion simulation and exact/approximate maximum likelihood | Considered; its approximate transition machinery is unnecessary for this small analytic Gaussian model and does not provide the required Bayesian evidence calculation. |
| [statsmodels](https://www.statsmodels.org/) | Standard linear-model fitting | Used by the preserved likelihood implementation. |
| [Jupyter nbformat, nbclient and nbconvert](https://jupyter.org/) | Notebook structure, clean-kernel execution, HTML export | Used to build, execute and render the notebook. |

Only model-specific drift, time-clock, prior and data-routing code is custom. No custom MCMC sampler or numerical SDE integrator is implemented. The legacy Bayesian integrator uses SciPy quadrature primitives and is retained to reproduce its earlier prior exactly. Installing more SDE packages would not improve the exact likelihood.

The new diffusion follows the Gaussian time-change and transition-product approach in [Erdil, Besiroglu & Ho (2024), §§4.3.1 and 4.4](https://arxiv.org/abs/2405.10494). It is an adaptation to an ECI time trend, not an implementation of their separate Feller/Jones production model. No observed research-input process is supplied, so neither its input elasticity nor its idea-production exponent is identified here.

# Attribution

The analysis uses Epoch AI public ECI data, attributed in `data/README.md`, and the public frontier roster discussed by METR.

The statistical-reporting workflow and `analysis/assumption_checks.py` draw on K-Dense's [statistical-analysis skill](https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/statistical-analysis). The helper is a reduced extract containing the normality screen and its validation functions. Its MIT license is included in `K-DENSE-LICENSE.txt`.

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). The current arXiv record was checked on 4 December 2026.

The initial notebook scaffold and notebook quality checklist came from OpenAI's [Jupyter Notebook skill](https://github.com/openai/skills/tree/main/skills/.curated/jupyter-notebook). The scientific content, data adaptation and analysis-specific notebook cells were prepared for this project.

The SDE inference uses [dynesty](https://doi.org/10.5281/zenodo.3348367): Speagle (2020), [MNRAS 493, 3132–3158](https://doi.org/10.1093/mnras/staa278), with static nested sampling following Skilling (2006), [Bayesian Analysis 1, 833–859](https://doi.org/10.1214/06-BA127). The notebook's methods describe the precise likelihood and priors separately from the inference software.

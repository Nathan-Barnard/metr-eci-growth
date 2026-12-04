# Data

Public ECI and METR AECI are fitted separately. Public ECI dates are release dates; METR's chart dates are internal-availability dates. The scores use different benchmark calibrations.

## Public ECI

`frontier-releases.csv` contains the matched release roster. The two `anthropic_metr12_*` panels have the same 12 models, with either 30 October historical scores or 7 November Bayesian-score estimates. These are alternative calibrations of one sample.

`all-public-source.csv` contains the 3 November frequentist ECI snapshot. Selecting public Anthropic models dated on or after 1 October 2024 gives 20 observations on 18 dates. Same-day variants enter only the regression comparison, not the SDE.

## METR report

`metr-chart-points.csv` contains 16 filled frontier markers from [METR's main AECI chart](https://metr.org/assets/images/ai-rd-acceleration-assessment/aeci-main.png): nine public models and seven internal snapshots. Hollow non-frontier markers are excluded, as in the report's main fit. Model labels are transcribed from that figure.

The `x` and `y` columns record pixel centers. January 2025 and January 2026 axis ticks calibrate dates; printed score ticks calibrate AECI. `day` preserves the fractional number of days since 1 January 2025. Statistical fits use the recovered calendar dates in `date`, rounded down to a day. Displayed scores are rounded to one decimal; fitting uses the full recovered coordinate.

`metr-chart-calibration.json` records the source image hash and axis calibration. `scripts/recover_metr_chart.py` repeats the extraction. Regressing the recovered coordinates on two connected straight segments gives a post/pre slope ratio of 1.9058, compared with METR's printed 1.90. This checks the chart extraction. METR's score uncertainty intervals come from its benchmark measurement model; the joint uncertainty needed to reproduce them is unavailable in the chart.

The break at 7 October 2025 was selected in METR's analysis. The notebook's comparisons condition on that date and on the recovered score estimates. A two-pixel perturbation exercise checks extraction precision separately from score uncertainty.

## Threshold model and reference tables

`structural-evidence.json` holds nine relative log marginal likelihoods for each of the Anthropic, OpenAI and pooled threshold/background models. The notebook reweights these fitted-model outputs. The Anthropic fit conditions on an anchor and threshold-crossing score, retains nine outcomes and ends at 7 September 2026.

`reference-*.csv` hold numerical comparisons used to check the public-ECI calculations. `MANIFEST.json` contains hashes of the frozen inputs.

Sources: [Epoch AI](https://epoch.ai/eci), attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [METR's Anthropic assessment](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/). The METR observations are approximate readings of its published figure.

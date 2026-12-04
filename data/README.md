# Data and provenance

These are frozen public-data extracts used for the December 2026 notebook. No new model releases or score revisions are downloaded at execution time.

- `frontier-releases.csv` preserves the matched release roster and score vintages from the 8 November 2026 analysis. The notebook selects the two `anthropic_metr12_*` panels: the same 12 models and public dates, with 30 October historical scores or 7 November Bayesian-score estimates. The other panels preserve the original extraction but are not used as additional Anthropic observations.
- `all-public-source.csv` is the frozen 3 November frequentist ECI source used by the earlier analysis. The notebook selects public Anthropic rows with release dates on or after 1 October 2024, giving 20 rows on 18 dates. Same-day variants are retained only in that regression comparison. They are not used as zero-duration SDE transitions.
- `structural-evidence.json` contains the nine saved relative log marginal likelihoods for the Anthropic, OpenAI and pooled threshold/background models, plus per-seed evidence and integration diagnostics. These are fitted-model outputs, not raw measurements. The notebook reweights them; it does not rerun the large structural fit. Its Anthropic analysis conditioned on an anchor and the threshold-crossing score, retained nine outcomes and used a 7 September 2026 cutoff.
- `reference-*.csv` are numerical reference tables from the December reconstruction. Validation compares new calculations to these records; the tables displayed in the notebook are calculated, not copied from these CSVs.
- `MANIFEST.json` records SHA-256 hashes of each frozen input.

**Sources:** [Epoch Capabilities Index](https://epoch.ai/eci), and the public-release frontier identified in [METR's Anthropic AI R&D Acceleration Assessment](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/). Epoch AI data are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extracts join model identities to public dates and preserve distinct score vintages; they are not METR's private internal AECI series. The public dates, score uncertainty, anchor treatment and frontier selection differ between the legacy structural and direct-trend models.

Private conversations, internal source notes and the live working manuscript are not inputs to this public repository.

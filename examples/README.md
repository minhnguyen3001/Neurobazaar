# Example files

## `ood_scores_synthetic.csv`

**Synthetic data.** The scores are random numbers written by `make_ood_scores.py` with a fixed seed. They do not come from a real model or detector and say nothing about how MSP or energy scores compare in practice.

300 in-distribution (ID) and 100 out-of-distribution (OOD) rows, two score columns:

- `ood_score_energy`: higher means more likely OOD.
- `ood_score_msp`: like a maximum softmax probability, higher means in-distribution. Tick "Higher = ID" for it on the analysis page.

## File format

A UTF-8, comma-separated CSV file with a header row.

| Column | Required | Values |
|---|---|---|
| `is_ood` | yes | `0`/`1`, `true`/`false` or `id`/`ood`, in any case. Both classes must be present. |
| `ood_score` or `ood_score_<method>` | at least one | Finite numbers, one column per detection method. Higher means more likely OOD, unless you tick "Higher = ID". |
| `sample_id` | no | Any text. Not used by the analysis yet. |

Other columns are ignored. Missing or invalid labels and scores are reported, never skipped or replaced. By default a file may have up to 1,000,000 rows (`NEUROBAZAAR_ANALYSIS_MAX_ROWS`) and 20 score columns.

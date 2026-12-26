# Example files

## `ood_scores_synthetic.csv`

**Synthetic data.** The scores are random numbers written by `make_ood_scores.py` with a fixed seed. They do not come from a real model or detector and say nothing about how MSP or energy scores compare in practice.

300 in-distribution (ID) and 100 out-of-distribution (OOD) rows, two score columns:

- `ood_score_energy`: higher means more likely OOD.
- `ood_score_msp`: like a maximum softmax probability, higher means in-distribution. Tick "Higher = ID" for it on the analysis page.

## `classification_synthetic.csv`

**Synthetic data.** Labels and predictions are random, written by `make_classification.py` with a fixed seed. No real classifier is involved. The confidences are random too, drawn to fit each made-up model.

400 rows, four imbalanced classes (240, 100, 45 and 15 samples) and two made-up models:

- `y_pred_model_a`: good on the large classes, poor on the small ones. `confidence_model_a` is overconfident on purpose.
- `y_pred_model_b`: similar recall on every class, but lower accuracy overall. `confidence_model_b` is drawn to be well calibrated.

## File format

A UTF-8, comma-separated CSV file with a header row. It needs the columns of at least one analysis and may have both. A problem in the columns of one analysis does not block the other.

| Column | Needed for | Values |
|---|---|---|
| `is_ood` | OOD detection | `0`/`1`, `true`/`false` or `id`/`ood`, in any case. OOD detection needs both kinds of rows. |
| `ood_score` or `ood_score_<method>` | OOD detection, at least one | Finite numbers, one column per detection method. Higher means more likely OOD, unless you tick "Higher = ID". |
| `y_true` | classification | The actual class: any text or number. |
| `y_pred` or `y_pred_<model>` | classification, at least one | The predicted class, one column per model. |
| `confidence` or `confidence_<model>` | confidence and calibration, optional | The model's probability for the class it predicts, from 0 to 1. `confidence` belongs to `y_pred`, `confidence_<model>` to `y_pred_<model>`. |
| `sample_id` | nothing | Any text. Not used by the analysis yet. |

Other columns are ignored. Missing or invalid labels and scores are reported, never skipped or replaced.

Class labels are compared as text, without surrounding spaces: `cat` and `Cat` are different classes, and so are `1` and `1.0`. With an `is_ood` column, classification metrics use only the ID rows, and `y_true` and `y_pred` may be empty in OOD rows.

Confidence analysis uses the same rows as classification and needs valid classification columns. A missing or invalid value in any confidence column blocks the confidence analysis, but not the other two. Models without a confidence column are listed as unavailable, and confidence columns without a prediction column are reported and not used.

By default a file may have up to 1,000,000 rows (`NEUROBAZAAR_ANALYSIS_MAX_ROWS`), 20 score columns, 20 prediction columns and 100 distinct classes.

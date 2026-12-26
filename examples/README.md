# Example files

Both files are built from real data by `python examples/make_real_examples.py`, run from the project root. It writes them to `examples/data/`, which is not committed.

## `digits_results.csv`

Real handwritten digits from the [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80) data (E. Alpaydin and C. Kaynak, CC BY 4.0), as shipped with scikit-learn: 8x8 images from 43 people.

Method:

- A logistic regression and a random forest are trained on 60% of the images of digits 0 to 6.
- The file holds the other 40% of those digits (506 ID rows) and every image of 7, 8 and 9 (533 OOD rows). No model saw a 7, 8 or 9 in training.
- `ood_score_msp` (logistic regression's highest probability; tick "Higher = ID"), `ood_score_energy` (from its logits) and `ood_score_knn` (distance to the 10th nearest training image).
- `probability_logreg:0` to `probability_logreg:6` and `probability_forest:0` to `probability_forest:6` are the probabilities of the two models for every class they know, as given by `predict_proba`. The largest one of a row is its `confidence`.
- `pixel_0` to `pixel_63` are the raw image, row by row, with values from 0 to 16.

The numbers describe these small models on this dataset only. They are not a benchmark of the three OOD methods.

## `wine.csv`

13 chemical measurements of 178 wines from three cultivars, from the [UCI Wine](https://archive.ics.uci.edu/dataset/109) data (S. Aeberhard and M. Forina, CC BY 4.0), as shipped with scikit-learn.

## File format

A UTF-8, comma-separated CSV file with a header row. It needs the columns of at least one analysis and may have both. A problem in the columns of one analysis does not block the other.

| Column | Needed for | Values |
|---|---|---|
| `is_ood` | OOD detection | `0`/`1`, `true`/`false` or `id`/`ood`, in any case. OOD detection needs both kinds of rows. |
| `ood_score` or `ood_score_<method>` | OOD detection, at least one | Finite numbers, one column per detection method. Higher means more likely OOD, unless you tick "Higher = ID". |
| `y_true` | classification | The actual class: any text or number. |
| `y_pred` or `y_pred_<model>` | classification, at least one | The predicted class, one column per model. |
| `confidence` or `confidence_<model>` | confidence and calibration, optional | The model's probability for the class it predicts, from 0 to 1. `confidence` belongs to `y_pred`, `confidence_<model>` to `y_pred_<model>`. |
| `probability:<class>` or `probability_<model>:<class>` | curves for each class, optional | The model's probability for this class, from 0 to 1, with one column for every class. `probability:cat` belongs to `y_pred`, `probability_<model>:cat` to `y_pred_<model>`. A row need not sum to 1. |
| `emb_<name>` | embedding page, optional | Finite numbers: the features to project. Without them, the page uses the other numeric columns. |
| `sample_id` | comparing result files, optional | Any text, different in every row. The page that compares result files uses it to check that they hold the same samples, and the embedding page shows it. |

Other columns are ignored. Missing or invalid labels and scores are reported, never skipped or replaced.

Class labels are compared as text, without surrounding spaces: `cat` and `Cat` are different classes, and so are `1` and `1.0`. With an `is_ood` column, classification metrics use only the ID rows, and `y_true` and `y_pred` may be empty in OOD rows.

Confidence analysis uses the same rows as classification and needs valid classification columns. A missing or invalid value in any confidence column blocks the confidence analysis, but not the other two. Models without a confidence column are listed as unavailable, and confidence columns without a prediction column are reported and not used.

The curves for each class use the same rows and also need valid classification columns. `<class>` is compared with the class labels as text, without surrounding spaces. A model needs a column for every class in `y_true` and in its own predictions; without some of them it gets no curves, and the page names the missing classes. A missing or invalid value, or a repeated column, blocks the curves of all models, but no other analysis. Columns of a model or class that the file does not have are listed as not used.

By default a file may have up to 1,000,000 rows (`NEUROBAZAAR_ANALYSIS_MAX_ROWS`), 20 score columns, 20 prediction columns, 100 distinct classes and 5,000,000 values (rows × columns) in the probability columns.

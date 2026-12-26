# How to use Neurobazaar

Every page works on a CSV file you upload on the Datasets page. To get files to try, see the [example files](../examples/README.md).

## Exploring a Dataset

Upload any comma-separated CSV file with a header row on the Datasets page and click **Explore** in its row. The page describes every column and lets you pick a column to chart and two numeric columns to plot against each other.

- Empty cells and `NA`, `N/A`, `#N/A`, `<NA>`, `NaN`, `null` and `None` (in any case) count as missing.
- A column is numeric when at least 80% of its values are numbers. The other values are reported, and left out of the statistics.
- Outlier candidates lie more than 1.5 × IQR outside the quartiles. They are values to check, not errors.
- By default a file may have up to 1,000,000 rows (`NEUROBAZAAR_ANALYSIS_MAX_ROWS`), 100 columns and 5,000,000 values. Larger files are refused, not cut off.

To try it, upload `examples/data/wine.csv` (see [example files](../examples/README.md)).

## Comparing Two Datasets

Click **Compare** in the row of a CSV file, choose a second one and click **Compare**. The file whose row you clicked is the reference, such as the data a model was trained on. The second one is the current file. The page compares the columns that have the same name in both, largest drift first, lists the columns it could not compare and why, and charts one column.

- **PSI** (population stability index): 0 means the same distribution. Below 0.1 is shown as small, from 0.25 as large and in between as moderate. These are a rule of thumb, not a test.
- **KS** (Kolmogorov-Smirnov, numeric columns): a small p-value with many rows can be a tiny difference, and among many columns some small p-values occur by chance.
- Check how many values were compared: the PSI of a few dozen rows can be chance.
- Labels and predictions (`y_true`, `is_ood`, `y_pred*`) are compared as categories. A column with more than 50 distinct values in the two files together is not compared as categories.

To try it, split `examples/data/wine.csv` into two files (see [example files](../examples/README.md)).

## Exploring an Embedding

Click **Embedding** in the row of a CSV file to see its samples in two dimensions. Click a point, or use the list, to see its row, its nearest neighbors in the original feature space and, for square `pixel_0` ... `pixel_N` columns, its image.

- **Features:** the columns named `emb_*`, or without them every numeric column that is not an id, a label or a model output. Rows without a finite number in every feature are left out and counted.
- **Methods:** PCA (up to 2,000 points) and t-SNE (up to 1,500), with fixed seeds. Larger files are sampled, and the page says so. A file may have up to 2,100 columns and 5,000,000 values.
- **Feature scale:** features are standardized by default, except `emb_*` and `pixel_*` columns, which already share one scale.
- **Color:** any column, or correct vs wrong for each `y_pred` column.

A 2D projection distorts high-dimensional distances. In t-SNE, cluster sizes and the distances between clusters have no meaning.

To try it, upload `examples/data/digits_results.csv`.

## Analyzing OOD Detection Results

1. Save your detector outputs as a CSV file with an `is_ood` column and one `ood_score_<method>` column per detection method. The full format is in [`examples/README.md`](../examples/README.md).
2. Upload the file on the Datasets page and click **Analyze** in its row.
3. Compare the methods by AUROC, AUPR and FPR at 95% TPR. Tick **Higher = ID** for scores such as maximum softmax probability, where a higher value means in-distribution.
4. Move the threshold slider to see the confusion matrix and the position on the ROC and precision-recall curves.

## Analyzing Classification Results

Upload a CSV file with a `y_true` column and one `y_pred_<model>` column per model, then click **Analyze**. The page compares the models and shows per-class metrics and a confusion matrix for the selected one. A file can hold both OOD and classification columns; classification then uses only the in-distribution rows.

Add a `confidence_<model>` column with the model's probability for its predicted class to also see how well its confidence matches its accuracy. High confidence does not prove that a prediction is correct.

Add one `probability_<model>:<class>` column for every class, such as `probability_forest:cat`, to also see the ROC and precision-recall curves of each class against all the others, with its AUROC and average precision. Read the precision-recall curve against the dashed line, which is the share of rows that belong to the class. A class that no row has, or that every row has, shows n/a and is left out of the averages.

## Comparing Results Across Files

On the Analyze page, click **Compare these results with other files**, tick up to 4 more CSV files and click **Compare**. One table ranks the OOD detection methods of all files by AUROC and another ranks the classification models by accuracy, with the same numbers as on the Analyze page.

A ranking is only fair when every model was scored on the same samples. To let the page check this, give each file a `sample_id` column with a different value in every row. Each file is compared with the first one in the table:

- **same samples:** both files have the same `sample_id` values, and each has the same `is_ood` and `y_true` where both files give one. Classification looks only at the in-distribution rows.
- **different samples:** the page says what differs and for how many samples.
- **cannot tell:** a `sample_id` column is missing, or it has empty or repeated values.

The page warns you unless every file has the same samples. It never drops or matches up rows: each number always covers all the rows its analysis uses in that file. The check compares ids and labels, not the images or measurements behind them.

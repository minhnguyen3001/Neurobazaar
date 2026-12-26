<h1 align="center">Neurobazaar</h1>

<p align="center">
  <b>Look inside your datasets and your models</b><br>
  <br>
  Upload a CSV file and explore the data, score out-of-distribution detectors,<br>
  compare classifiers, check their confidence and see the samples in two dimensions.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-under%20development-DFB317" alt="status: under development">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12 or newer">
  <img src="https://img.shields.io/badge/Django-5.2-092E20?logo=django&logoColor=white" alt="Django 5.2">
  <img src="https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white" alt="NumPy and SciPy">
  <img src="https://img.shields.io/badge/scikit--learn-PCA%20%2B%20t--SNE-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn: PCA and t-SNE">
  <img src="https://img.shields.io/badge/trame-VTK-2B6CB0" alt="trame and VTK">
  <img src="https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white" alt="Vue 3">
  <img src="https://img.shields.io/badge/MongoDB-GridFS%20(optional)-47A248?logo=mongodb&logoColor=white" alt="MongoDB GridFS, optional">
  <img src="https://img.shields.io/badge/license-BSD--3--Clause-0A7BBB" alt="license: BSD-3-Clause">
</p>

<p align="center">
  <a href="docs/guide.md"><b>How to use</b></a> &nbsp;|&nbsp;
  <a href="examples/README.md">File format and example data</a>
</p>

Runs on your own machine. No API keys, no paid services. It is under active development, so pages and file formats may change.

## What you can do

| | |
|---|---|
| 🔎 **Explore a dataset** | Column types, missing values, duplicates, statistics, outlier candidates, distributions, correlations and scatter plots of any CSV file. |
| 🔁 **Compare two datasets** | Which columns drifted between a reference and a current file: PSI, Kolmogorov-Smirnov test, missing values, new categories and overlaid distributions. |
| 🚨 **Score OOD detectors** | AUROC, AUPR and FPR at 95% TPR, score histograms, ROC and precision-recall curves, an adjustable threshold, methods side by side. |
| 🎯 **Compare classifiers** | Accuracy, balanced accuracy, precision, recall and F1 overall and per class, with confusion matrices, and ROC and precision-recall curves for each class. |
| 🏆 **Rank results across files** | OOD detectors and classifiers from up to five result files in one table each, with a warning when the files do not hold the same samples. |
| 🌡️ **Check confidence** | Reliability diagrams, calibration errors, Brier score and accuracy at confidence thresholds. |
| 🗺️ **See the embedding** | PCA or t-SNE, colored by any column, with each sample's values, image and nearest neighbors. |
| 🗄️ **Keep datasets** | On the local filesystem or in MongoDB GridFS, as public, private and favorite lists. |

New to it? The [guide](docs/guide.md) says which columns each page needs and how to read the results.

## How it works

```mermaid
flowchart LR
    U(["📄 Your CSV file"]) -->|upload| S[("🗄️ Datastore: local disk or MongoDB")]
    S --> A["🧮 Analysis services (NumPy, scikit-learn)"]
    A --> P["📊 Django pages with SVG charts"]
```

- **The analysis code takes files and arrays, not requests**, so it is tested on its own.
- **Bad input is rejected with a message that names the column.** Values are never silently dropped or converted.
- **Private datasets are visible only to their owner**, on every page that reads them.
- **The trame/VTK histogram apps are experimental** and run separately from the web pages.

## Quick start

| Goal | Command |
|---|---|
| Get the code | `git clone https://github.com/minhnguyen3001/Neurobazaar.git && cd Neurobazaar` |
| Install | `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.lock` |
| Run it locally | `export DJANGO_DEBUG=1 && python manage.py migrate && python manage.py runserver` → http://127.0.0.1:8000 |
| Build the example files | `python examples/make_real_examples.py` → `examples/data/` |
| Workspaces page only | `npm ci && npm run dev`, and in a second terminal `python trame/server.py` |
| Tests | `DJANGO_DEBUG=1 python manage.py test` |
| Production build | `npm run build && python manage.py collectstatic` |

Then register on the site, upload `examples/data/digits_results.csv` on the Datasets page and click **Analyze**.

You need [Python 3.12 or newer](https://www.python.org/) and [Git](https://git-scm.com/). [Node.js](https://nodejs.org/) 26.15.0 (pinned in `.nvmrc`; `nvm install` picks it up) is only for the front end, and [MongoDB](https://www.mongodb.com/try/download/community) only for MongoDB datastores (a superuser adds them; create one with `python manage.py createsuperuser`).

Without `DJANGO_DEBUG=1`, `DJANGO_SECRET_KEY` and `DJANGO_ALLOWED_HOSTS` are required. All settings are listed in [`.env.example`](.env.example).

## Results so far

Measured on the example file built from real handwritten digits ([method](examples/README.md#digits_resultscsv)): two small models trained on digits 0 to 6, tested on 506 unseen images of those digits and 533 images of 7, 8 and 9.

| OOD score | AUROC | FPR at 95% TPR |
|---|---|---|
| Maximum softmax probability (logistic regression) | 0.965 | 13.6% |
| Energy (logistic regression) | 0.967 | 13.0% |
| 10th nearest training image | 0.956 | 14.8% |

| Model, on the 506 images of digits 0 to 6 | Accuracy | Expected calibration error |
|---|---|---|
| Logistic regression | 98.0% | 0.054 |
| Random forest | 98.6% | 0.160 |

The random forest is slightly more accurate here, and its confidence matches its accuracy much worse. These numbers describe these small models on this dataset only. They are not a benchmark of the methods.

## Repository

```
neurobazaar/        Django settings and services: analysis and datastores
home/               Django app: views, models and tests
templates/          HTML pages
static/src/         chart scripts and the Vue client
trame/              experimental trame/VTK apps
examples/           builds the example files from real data
docs/               how to use each page
Minh/, djangotesting/   experiments
```

## Limitations

- **Not ready for public deployment.** MongoDB datastore passwords are stored unencrypted, and the `vue-vtk-js` library ships old copies of some code inside it, which `npm audit` cannot see.
- **Large files are slow to open the first time.** A file with 5 million values takes about 5 seconds and up to 750 MB of memory. Each server process then keeps the parsed contents of up to 50 MB of recently viewed files (`NEUROBAZAAR_CACHE_MB`), which can take about 9 times that in memory. A file larger than this limit is read again on every request.
- Only comma-separated CSV is read, not semicolon-separated files. ID-like numbers are treated as numbers.
- A file may have up to 1,000,000 rows by default. Larger files are refused, not cut off.
- **The trame histogram server has one shared session and no login.** Everyone connected to it shares one chart, so they see the column names of a file someone else loaded. Keep it on your own machine. It takes files up to 100 MB.
- Not tested yet: the charts and sliders of the analysis pages in a live browser, screen readers, browsers other than Chrome and MongoDB against a real server.

## Contributing

Run `DJANGO_DEBUG=1 python manage.py test` before committing. Every push to `main` is tested and the front end is built (`.github/workflows/tests.yml`).

## License

[BSD 3-Clause](LICENSE). The datasets behind the examples keep their own licenses (CC BY 4.0, see [`examples/README.md`](examples/README.md)).

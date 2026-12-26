# Neurobazaar (Under development)

**Machine learning analysis, evaluation and visualization platform**

![Status](https://img.shields.io/badge/status-under%20development-yellow)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-backend-092E20?logo=django&logoColor=white)
![Vue.js](https://img.shields.io/badge/Vue.js-3-4FC08D?logo=vuedotjs&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-database-47A248?logo=mongodb&logoColor=white)

> ⚠️ **Under active development.** Structure, features, and APIs are still evolving and may change without notice.

---

## Table of Contents

- [About](#about)
- [Key Capabilities](#key-capabilities)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Getting Started](#getting-started)
- [Running the App](#running-the-app)
- [Exploring a Dataset](#exploring-a-dataset)
- [Exploring an Embedding](#exploring-an-embedding)
- [Analyzing OOD Detection Results](#analyzing-ood-detection-results)
- [Analyzing Classification Results](#analyzing-classification-results)
- [Building for Production](#building-for-production)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## About

Neurobazaar started as a tool for visualizing Out-of-Distribution (OOD) detection scores and is growing into a place to explore datasets, evaluate models and understand their behaviour. It is a Django app with [trame](https://kitware.github.io/trame/)/[VTK](https://vtk.org/) visualizations and a Vue 3 client.

## Key Capabilities

Works today:

- **Dataset overview** of any CSV file: column types, missing values, duplicates, statistics, outlier candidates, distributions, correlations, scatter plots and a preview
- **OOD results analysis** of a CSV of detector scores: AUROC, AUPR, FPR at 95% TPR, score histograms, ROC and precision-recall curves, an adjustable threshold and side-by-side method comparison
- **Classification metrics** of a CSV of true and predicted classes: accuracy, balanced accuracy, macro and weighted precision, recall and F1, per-class metrics, confusion matrices and side-by-side model comparison
- **Confidence and calibration** of the same models: reliability diagrams, calibration errors, top-label Brier score, confidence of correct and incorrect predictions, and accuracy at confidence thresholds
- **Embedding explorer** of any CSV file with numeric features: PCA and t-SNE, colored by any column, with the values, image and nearest neighbors of each sample
- **Dataset storage** on the local filesystem or MongoDB GridFS, with public, private and favorite lists
- **Experimental trame/VTK histogram apps**, run separately from the web app

## Tech Stack

### Backend
- Python, Django
- MongoDB via `pymongo`
- NumPy, Pandas, Matplotlib, scikit-learn

### Visualization
- [trame](https://kitware.github.io/trame/) — `trame-server`, `trame-client`, `trame-components`, `trame-vuetify`, `trame-vtk`, `trame-matplotlib`
- [VTK](https://vtk.org/) (Python) and [`@kitware/vtk.js`](https://kitware.github.io/vtk-js/) (browser)

### Data Processing
- [Dask](https://www.dask.org/) — `dask[complete]`, `dask-histogram`
- `boost-histogram`

### Frontend
- Vue 3 + Vuetify 3
- Vite, with `vue-vtk-js` and `wslink`
- `django-vite` to wire the Vite build into Django templates

## Project Structure

```
Neurobazaar/
├── neurobazaar/        # Django project (settings, URLs, WSGI/ASGI config)
├── home/               # Django app
├── djangotesting/      # Django app / experiments
├── trame/              # trame-based visualization application(s)
├── vtk/                # Committed copy of the VTK source
├── static/src/         # Vue front-end source (bundled by Vite)
├── templates/          # Django HTML templates
├── examples/           # Synthetic example files and the results file format
├── Minh/               # Author's working directory
├── manage.py           # Django management entry point
├── requirements.txt    # Python dependencies
├── package.json        # Frontend (Vue/Vite) dependencies & scripts
├── vite.config.js      # Vite build configuration
├── test_app.py         # Experimental trame histogram app
├── .gitmodules         # Git submodule definitions
└── LICENSE             # BSD 3-Clause license
```

> `Minh/` is a working folder that isn't fully documented yet — flesh this section out as the project settles.

## Prerequisites

- Python 3.12 or newer (required by the pinned dependencies)
- [Node.js and npm](https://nodejs.org/)
- Optional: [MongoDB](https://www.mongodb.com/try/download/community), only for MongoDB datastores
- [Git](https://git-scm.com/)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/minhnguyen3001/Neurobazaar.git
cd Neurobazaar
```

### 2. Set up the Python backend

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.lock
```

`requirements.lock` pins every package, including indirect dependencies. `requirements.txt` lists only the direct ones.

### 3. Set up the frontend

```bash
npm ci
```

### 4. Configure the environment

Settings come from environment variables, listed in `.env.example`. For local development, debug mode is enough:

```bash
export DJANGO_DEBUG=1
```

Without `DJANGO_DEBUG=1`, `DJANGO_SECRET_KEY` and `DJANGO_ALLOWED_HOSTS` are required.

MongoDB is optional. A superuser adds MongoDB datastores on the Datastore page.

### 5. Apply Django migrations

```bash
python manage.py migrate
```

Optionally, create an admin user:

```bash
python manage.py createsuperuser
```

## Running the App

During development, run the Django backend and the Vite dev server side by side:

```bash
# Terminal 1 — Django backend
python manage.py runserver

# Terminal 2 — Vite dev server (hot-reloading frontend)
npm run dev
```

Then open `http://127.0.0.1:8000/` in your browser.

## Exploring a Dataset

Upload any comma-separated CSV file with a header row on the Datasets page and click **Explore** in its row. The page describes every column and lets you pick a column to chart and two numeric columns to plot against each other.

- Empty cells and `NA`, `N/A`, `#N/A`, `<NA>`, `NaN`, `null` and `None` (in any case) count as missing.
- A column is numeric when at least 80% of its values are numbers. The other values are reported, and left out of the statistics.
- Outlier candidates lie more than 1.5 × IQR outside the quartiles. They are values to check, not errors.
- By default a file may have up to 1,000,000 rows (`NEUROBAZAAR_ANALYSIS_MAX_ROWS`), 100 columns and 5,000,000 values. Larger files are refused, not cut off.

To try it, upload `examples/data/wine.csv` (see [Example data](#example-data)).

## Exploring an Embedding

Click **Embedding** in the row of a CSV file to see its samples in two dimensions. Click a point, or use the list, to see its row, its nearest neighbors in the original feature space and, for square `pixel_0` ... `pixel_N` columns, its image.

- **Features:** the columns named `emb_*`, or without them every numeric column that is not an id, a label or a model output. Rows without a finite number in every feature are left out and counted.
- **Methods:** PCA (up to 2,000 points) and t-SNE (up to 1,500), with fixed seeds. Larger files are sampled, and the page says so. A file may have up to 2,100 columns and 5,000,000 values.
- **Feature scale:** features are standardized by default, except `emb_*` and `pixel_*` columns, which already share one scale.
- **Color:** any column, or correct vs wrong for each `y_pred` column.

A 2D projection distorts high-dimensional distances. In t-SNE, cluster sizes and the distances between clusters have no meaning.

To try it, upload `examples/data/digits_results.csv`.

## Analyzing OOD Detection Results

1. Save your detector outputs as a CSV file with an `is_ood` column and one `ood_score_<method>` column per detection method. The full format is in [`examples/README.md`](examples/README.md).
2. Upload the file on the Datasets page and click **Analyze** in its row.
3. Compare the methods by AUROC, AUPR and FPR at 95% TPR. Tick **Higher = ID** for scores such as maximum softmax probability, where a higher value means in-distribution.
4. Move the threshold slider to see the confusion matrix and the position on the ROC and precision-recall curves.

## Analyzing Classification Results

Upload a CSV file with a `y_true` column and one `y_pred_<model>` column per model, then click **Analyze**. The page compares the models and shows per-class metrics and a confusion matrix for the selected one. A file can hold both OOD and classification columns; classification then uses only the in-distribution rows.

Add a `confidence_<model>` column with the model's probability for its predicted class to also see how well its confidence matches its accuracy. High confidence does not prove that a prediction is correct.

## Example data

The examples are built on your machine from real datasets that ship with scikit-learn:

```bash
python examples/make_real_examples.py
```

This writes `examples/data/digits_results.csv` (outputs of two models on handwritten digits, for every analysis) and `examples/data/wine.csv` (wine measurements, for **Explore**). Sources and method are in [`examples/README.md`](examples/README.md).

## Building for Production

```bash
npm run build
python manage.py collectstatic
```

## Testing

```bash
DJANGO_DEBUG=1 python manage.py test
```

## Roadmap

- [x] Pinned dependencies and lockfile
- [x] OOD results analysis
- [x] Classification metrics and confusion matrices
- [x] Confidence and calibration analysis
- [ ] Model and experiment comparison
- [x] Dataset overview
- [x] Embedding views
- [x] CI

## Contributing

Contributions, issues, and feature requests are welcome.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

## License

This project is licensed under the **BSD 3-Clause License** — see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Kitware](https://www.kitware.com/) for [trame](https://kitware.github.io/trame/) and [VTK](https://vtk.org/)
- [Vue.js](https://vuejs.org/), [Vuetify](https://vuetifyjs.com/), and [Vite](https://vitejs.dev/)
- [Dask](https://www.dask.org/) and the broader scientific Python ecosystem

---

Maintained by [@minhnguyen3001](https://github.com/minhnguyen3001)

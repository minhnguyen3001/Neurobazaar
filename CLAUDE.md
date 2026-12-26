# Neurobazaar

ML analysis, evaluation and visualization platform. Django app (`neurobazaar/`, `home/`, `templates/`), trame/VTK visualizations (`trame/`, `static/src/`). OOD detection analysis is a first-class feature, not the only one.

`vtk/` and `.mn/` are untracked local copies of third-party code and a virtual environment; `Minh/` and `djangotesting/` are experiments. Leave them out of searches and changes unless the task is about them.

## Commands

```bash
pip install -r requirements.lock        # Python 3.12+
DJANGO_DEBUG=1 python manage.py test
DJANGO_DEBUG=1 python manage.py migrate
DJANGO_DEBUG=1 python manage.py runserver
```

## Rules

- Dataset access goes through `visible_datasets` / `get_dataset_or_404` in `home/views.py`. Never look a dataset up by UUID alone.
- Analysis code in `neurobazaar/services/analysis/` takes files and arrays, not requests.
- Bad input data is rejected with a message naming the column; never silently dropped or coerced.
- Settings and secrets come from the environment; document new ones in `.env.example`.
- Exact dependency pins (`requirements.txt` + `requirements.lock`, `package.json` + `package-lock.json`); only releases at least 14 days old. Install with `npm ci`.
- Every model change ships with its migration.
- Examples and demos use real data (`python examples/make_real_examples.py`), never invented values. Tiny hand-made arrays are fine in unit tests.
- Do not commit dataset files: their licences need the owner's approval first.

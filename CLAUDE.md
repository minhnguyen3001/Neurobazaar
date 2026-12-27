# Neurobazaar

ML analysis, evaluation and visualization platform. Django app (`neurobazaar/`, `home/`, `templates/`), trame/VTK visualizations (`trame/`, `static/src/`). OOD detection analysis is a first-class feature, not the only one.

`vtk/` and `.mn/` are untracked local copies of third-party code and a virtual environment; `Minh/` and `djangotesting/` are experiments. Leave them out of searches and changes unless the task is about them.

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.lock        # Python 3.12+
DJANGO_DEBUG=1 python manage.py test
DJANGO_DEBUG=1 python manage.py migrate
DJANGO_DEBUG=1 python manage.py runserver
python examples/make_real_examples.py   # example CSVs in examples/data/
```

Front end and Workspaces only (Node version in `.nvmrc`; with nvm: `nvm use`):

```bash
npm ci
npm run build                           # or npm run dev
python trame/server.py                  # histogram server, port 8080
```

CI (`.github/workflows/tests.yml`) builds the front end and runs the tests on every push to `main`.

## Docs

`README.md` keeps the layout of the owner's other projects; page guides go in `docs/guide.md`, CSV column formats in
`examples/README.md`.

## Rules

- Dataset access goes through `visible_datasets` / `get_dataset_or_404` in `home/views.py`. Never look a dataset up by UUID alone.
- Analysis code in `neurobazaar/services/analysis/` takes files and arrays, not requests.
- Bad input data is rejected with a message naming the column; never silently dropped or coerced.
- Settings and secrets come from the environment; document new ones in `.env.example`.
- Exact dependency pins (`requirements.txt` + `requirements.lock`, `package.json` + `package-lock.json`); only releases at least 14 days old. Install with `npm ci`.
- Every model change ships with its migration.
- Results cached by `neurobazaar/services/parsed_files.py` are shared between requests: never change them.
- The trame server has no login and re-sends state to every browser: never put file contents or datastore ids in its state.
- Examples and demos use real data (`python examples/make_real_examples.py`), never invented values. Tiny hand-made arrays are fine in unit tests.
- Do not commit dataset files: their licences need the owner's approval first.

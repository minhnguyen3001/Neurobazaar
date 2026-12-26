"""Projects the feature columns of any CSV file to two dimensions, with colors and details for each point."""
import base64
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from .loader import (BAD_LABEL, CONFIDENCE_COLUMN, PREDICTION_COLUMN, PROBABILITY_COLUMN, SCORE_COLUMN, InvalidResults,
                     describe_rows, parse_label, parse_score, read_csv)
from .overview import MAX_POINTS, MISSING, describe_column, read_rows, sample_rows

EMBEDDING_COLUMN = re.compile(r'emb_.+')
PIXEL_COLUMN = re.compile(r'pixel_(\d+)', re.ASCII)
LABEL_COLUMNS = ('is_ood', 'y_true')
ID_COLUMNS = ('sample_id', 'id')
MAX_TSNE_POINTS = 1500
MIN_ROWS = 3
MIN_PERPLEXITY = 2
MAX_PERPLEXITY = 100
DEFAULT_PERPLEXITY = 30
NEIGHBORS = 5
MAX_CATEGORIES = 10  # As many as embedding.js has colors and shapes
MAX_VALUE_LENGTH = 80
MAX_DETAIL_VALUES = 150_000  # Points x columns sent to the page
MAX_IMAGE_BYTES = 2_000_000  # Points x pixels sent to the page


def load_features(file, max_rows, max_columns, max_cells):
    """Reads a binary CSV file and picks its feature columns. A file without usable ones raises InvalidResults."""
    return read_csv(file, lambda reader: _parse(reader, max_rows, max_columns, max_cells))


def is_label(name):
    return name in LABEL_COLUMNS or bool(PREDICTION_COLUMN.fullmatch(name))


def is_output(name):
    return (is_label(name) or name.lower() in ID_COLUMNS or
            any(column.fullmatch(name) for column in (CONFIDENCE_COLUMN, PROBABILITY_COLUMN, SCORE_COLUMN)))


def _parse(reader, *limits):
    table = read_rows(reader, *limits)
    header, names, rows, lines = (table[key] for key in ('header', 'names', 'rows', 'lines'))
    embedded = [i for i, name in enumerate(header) if EMBEDDING_COLUMN.fullmatch(name)]
    described = {i: describe_column([row[i] for row in rows], lines) for i in range(len(header)) if i not in set(embedded)}
    # The others are colored by category: labels are names of classes, even when they are written as numbers
    numbers = {i: column['numbers'] for i, column in described.items()
               if column['type'] == 'numeric' and not is_label(header[i])}
    problems = []
    for i in embedded:
        numbers[i] = np.array([parse_score(row[i]) for row in rows])
        bad = [row for row in np.flatnonzero(np.isnan(numbers[i])) if rows[row][i].strip().lower() not in MISSING]
        if bad:
            problems.append(f"Column {names[i]}: {describe_rows(bad, lines)} with a value that is not a number.")
    if problems:
        raise InvalidResults(*problems)
    features = embedded or [i for i in numbers if not is_output(header[i])]
    if not features:
        raise InvalidResults("There are no feature columns. Name them emb_<number>, or add numeric columns that are not "
                             "an id, a label or a model output.")

    values = np.column_stack([numbers[i] for i in features])
    finite = np.isfinite(values)
    return {
        **table,
        'numbers': numbers,
        'types': {i: column['type'] for i, column in described.items()},
        'features': features,
        'embedded': bool(embedded),
        'feature_names': [names[i] for i in features],
        'same_scale': all(EMBEDDING_COLUMN.fullmatch(header[i]) or PIXEL_COLUMN.fullmatch(header[i]) for i in features),
        'values': values,
        'complete': np.flatnonzero(finite.all(axis=1)),
        'incomplete': [{'name': names[i], 'count': int(count)}
                       for i, count in zip(features, (~finite).sum(axis=0)) if count],
    }


def position(table, name):
    """Where the only column with this name is, or None."""
    return table['header'].index(name) if table['header'].count(name) == 1 else None


def project(table, method, standardize, perplexity=''):
    """Places a sample of the complete rows in two dimensions.

    Returns a dict: kept (the row of each point), data (what embedding.js draws) and facts about the projection.
    """
    complete = table['complete']
    if len(complete) < MIN_ROWS:
        raise InvalidResults(f"Only {len(complete)} of {len(table['rows']):,} rows have a finite number in every feature "
                             f"column. A projection needs at least {MIN_ROWS}.")
    kept = complete[sample_rows(len(complete), MAX_TSNE_POINTS if method == 'tsne' else MAX_POINTS)]
    values = table['values'][kept]
    varies = values.min(axis=0) < values.max(axis=0)
    if varies.sum() < 2:
        raise InvalidResults("A projection needs at least two feature columns that are not constant.")
    if method == 'tsne':
        perplexity = check_perplexity(perplexity, len(kept))

    # Computed on numbers near 1, because squares of very large or small ones overflow or vanish
    with np.errstate(all='ignore'):
        values = values[:, varies]
        values = values - values.mean(axis=0)
        size = np.abs(values).max(axis=0 if standardize else None)
        values = values / size
        if standardize:
            values, size = values / values.std(axis=0), 1
    if not np.isfinite(values).all():
        raise InvalidResults("The numbers in the feature columns are too extreme to project.")

    if method == 'tsne':
        points = TSNE(perplexity=perplexity, init='pca', random_state=0, n_jobs=-1).fit_transform(values)
        variance = None
    else:
        pca = PCA(n_components=2, svd_solver='full')
        points = pca.fit_transform(values) * size
        variance = pca.explained_variance_ratio_.tolist()
    neighbors = NearestNeighbors(n_neighbors=min(NEIGHBORS, len(kept) - 1)).fit(values).kneighbors(return_distance=False)
    # Not the distances of kneighbors: for speed it computes them in a way that is inexact between near-duplicates
    distances = np.column_stack([np.linalg.norm(values - values[column], axis=1) for column in neighbors.T]) * size
    if not (np.isfinite(points).all() and np.isfinite(distances).all()):
        raise InvalidResults("The numbers in the feature columns are too extreme to project.")

    ids = next((i for i in (position(table, name) for name in ID_COLUMNS) if i is not None), None)
    # The columns that are not features come first, because the features of wide files do not all fit
    features = set(table['features'])
    order = sorted(range(len(table['names'])), key=lambda i: i in features)
    shown = sorted(order[:MAX_DETAIL_VALUES // len(kept)])
    rows = [table['rows'][row] for row in kept]
    return {
        'kept': kept,
        'perplexity': perplexity if method == 'tsne' else None,
        'constant': [name for name, used in zip(table['feature_names'], varies) if not used],
        'n_used': int(varies.sum()),
        'hidden_columns': len(order) - len(shown),
        'data': {
            'method': method,
            'variance': variance,
            'points': points.tolist(),
            'lines': [table['lines'][row] for row in kept],
            'ids': None if ids is None else [shorten(row[ids]) for row in rows],
            'columns': [table['names'][i] for i in shown],
            'rows': [[shorten(row[i]) for i in shown] for row in rows],
            'neighbors': neighbors.tolist(),
            'distances': distances.tolist(),
            'images': make_images(table, kept),
        },
    }


def check_perplexity(text, n_points):
    limit = min(MAX_PERPLEXITY, (n_points - 1) // 3)
    if limit < MIN_PERPLEXITY:
        raise InvalidResults(f"t-SNE needs at least {3 * MIN_PERPLEXITY + 1} complete rows. This file has {n_points}.")
    if not text.strip():
        return min(DEFAULT_PERPLEXITY, limit)
    value = parse_score(text)
    if not MIN_PERPLEXITY <= value <= limit:
        raise InvalidResults(f"The perplexity must be a number from {MIN_PERPLEXITY} to {limit} for {n_points:,} points: "
                             f"at most {MAX_PERPLEXITY}, and at most a third of the other points.")
    return value


def shorten(text):
    return text if len(text) <= MAX_VALUE_LENGTH else text[:MAX_VALUE_LENGTH - 1] + '…'


def make_images(table, kept):
    """Grayscale images of columns pixel_0 to pixel_N, or None unless they are features that form a square."""
    header = table['header']
    pixels = {int(match[1]): i for i in table['numbers'] if (match := PIXEL_COLUMN.fullmatch(header[i]))}
    side = round(len(pixels) ** 0.5)
    n_columns = sum(bool(PIXEL_COLUMN.fullmatch(name)) for name in header)
    if (side < 2 or side * side != len(pixels) or n_columns != len(pixels) or max(pixels) != len(pixels) - 1
            or len(kept) * len(pixels) > MAX_IMAGE_BYTES):
        return None
    values = np.column_stack([table['numbers'][pixels[i]][kept] for i in range(len(pixels))])
    if not np.isfinite(values).all():
        return None
    low, high = values.min(), values.max()
    with np.errstate(all='ignore'):
        shades = (values - low) / (high - low) * 255
    if not np.isfinite(shades).all():
        return None
    return {'side': side, 'low': float(low), 'high': float(high),
            'shades': [base64.b64encode(row.tobytes()).decode() for row in shades.round().astype(np.uint8)]}


def color_options(table):
    """What the points can be colored by: {key: label}. A column has its position as key, because names can repeat."""
    options = {}
    if position(table, 'y_true') is not None and table['header'].count('is_ood') < 2:
        options = {f'correct-{i}': f'Correct vs wrong: {table["names"][i]}'
                   for i, name in enumerate(table['header']) if PREDICTION_COLUMN.fullmatch(name)}
    return options | {str(i): name for i, name in enumerate(table['names'])}


def default_color(table):
    for name in LABEL_COLUMNS:
        if position(table, name) is not None:
            return str(position(table, name))
    categorical = [i for i, kind in table['types'].items() if kind in ('categorical', 'boolean')]
    return str(categorical[-1] if categorical else table['features'][0])


def describe_colors(table, key, kept):
    """The number or category of each point. key is one of color_options."""
    name = color_options(table)[key]
    if key.startswith('correct-'):
        return {'name': name, **categorize(compare(table, int(key.removeprefix('correct-')), kept), ('correct', 'wrong', 'OOD'))}
    i = int(key)
    if i in table['numbers']:
        values = table['numbers'][i][kept]
        finite = values[np.isfinite(values)]
        if len(finite):
            return {'name': name, 'values': [value if np.isfinite(value) else None for value in values.tolist()],
                    'range': [float(finite.min()), float(finite.max())]}
    texts = [table['rows'][row][i].strip() for row in kept]
    if table['header'][i] == 'is_ood':
        texts = [('ID', 'OOD', text)[parse_label(text)] for text in texts]
    return {'name': name, **categorize(texts, ('ID', 'OOD') if table['header'][i] == 'is_ood' else ())}


def compare(table, predicted, kept):
    """correct, wrong or OOD for each row, empty when a label it depends on is missing or unknown."""
    actual, ood = position(table, 'y_true'), position(table, 'is_ood')
    result = []
    for row in (table['rows'][row] for row in kept):
        label = 0 if ood is None else parse_label(row[ood])
        a, b = row[actual].strip(), row[predicted].strip()
        if label == BAD_LABEL or not label and (a.lower() in MISSING or b.lower() in MISSING):
            result.append('')
        else:
            result.append('OOD' if label else 'correct' if a == b else 'wrong')
    return result


def categorize(texts, order=()):
    """The most frequent texts as categories. A code past them is another text, and None a missing one."""
    counts = Counter(text for text in texts if text.lower() not in MISSING)
    top = [text for text, _ in counts.most_common(MAX_CATEGORIES)]
    # Whole numbers in numeric order, anything else in text order
    numeric = all(text.isdecimal() for text in top)
    top.sort(key=lambda text: (order.index(text) if text in order else len(order), len(text) if numeric else 0, text))
    codes = {text: code for code, text in enumerate(top)}
    return {
        'categories': [{'label': shorten(text), 'count': counts[text]} for text in top],
        'other': {'count': counts.total() - sum(counts[text] for text in top), 'distinct': len(counts) - len(top)},
        'missing': len(texts) - counts.total(),
        'codes': [codes.get(text, len(top)) if text in counts else None for text in texts],
    }

"""Compares the columns of a current CSV file with those of a reference file, to find what has drifted.

Categories are compared as they are written in the files, so 1 and 1.0 are two distinct ones.
"""
import numpy as np
from scipy.stats import ks_2samp

from . import ood
from .loader import PREDICTION_COLUMN, InvalidResults, read_csv
from .overview import MAX_CATEGORIES, count_present, describe_column, read_rows

MIN_SHARE = 1e-4  # An empty bin counts as this share, because the logarithm of zero would make the PSI infinite
MODERATE, LARGE = 0.1, 0.25  # The usual rule of thumb for the PSI
MAX_NEW = 10


def load_columns(file, max_rows, max_columns, max_cells):
    """Reads and describes a binary CSV file by column name. A file that cannot be read whole raises InvalidResults."""
    return read_csv(file, lambda reader: _parse(reader, max_rows, max_columns, max_cells))


def _parse(reader, *limits):
    data = read_rows(reader, *limits)
    columns = {}
    for i, name in enumerate(data['names']):
        if name in columns:  # A header can hold the very name that tells two repeated columns apart
            raise InvalidResults(f"Column {name} appears more than once.")
        values = [row[i] for row in data['rows']]
        columns[name] = {**describe_column(values, data['lines']), 'values': values}
    return {'n_rows': len(data['rows']), 'blank_lines': data['blank_lines'], 'columns': columns}


def compare(reference, current):
    """Drift of each column in both files, largest first. Those that cannot be compared come last, with the reason."""
    old, new = reference['columns'], current['columns']
    columns = [compare_column(name, old[name], new[name]) for name in old if name in new]
    return {
        'columns': sorted(columns, key=lambda column: (column['kind'] is None, -(column['psi'] or 0))),
        'only_reference': [name for name in old if name not in new],
        'only_current': [name for name in new if name not in old],
    }


def is_label(name):
    return name in ('y_true', 'is_ood') or bool(PREDICTION_COLUMN.fullmatch(name))


def finite(column):
    return column['numbers'][np.isfinite(column['numbers'])]


def compare_column(name, reference, current):
    sides = {'reference': reference, 'current': current}
    types = [column['type'] for column in sides.values()]
    label = is_label(name)
    numeric = types == ['numeric', 'numeric'] and not label
    result = {
        'name': name, 'kind': None, 'reason': None, 'psi': None, 'ks': None, 'p_value': None, 'level': None,
        **{side: {'missing_percent': column['missing_percent'], 'count': 0, 'mean': None, 'median': None}
           for side, column in sides.items()},
        'new_values': [], 'new_count': 0,
        # The notes are about reading a column as numbers, which is not done with labels
        'notes': [] if label else [f'{side.capitalize()}: {note}' for side, column in sides.items()
                                   for note in column['notes']],
    }
    empty = [side for side, column in sides.items()
             if column['type'] == 'empty' or numeric and column['stats'] is None]
    if empty:
        result['reason'] = f"The {empty[0]} file has no {'finite ' if numeric else ''}values in this column."
        return result
    if 'numeric' in types and not numeric and not label:
        result['reason'] = f"The column is {types[0]} in the reference file and {types[1]} in the current file."
        return result

    if numeric:
        for side, column in sides.items():
            result[side].update({key: column['stats'][key] for key in ('count', 'mean', 'median')})
            if count := column['non_finite']:
                result['notes'].append(f"{side.capitalize()}: {count:,} infinite value{'s' if count > 1 else ''} left "
                                       "out of the comparison.")
        a, b = finite(reference), finite(current)
        with np.errstate(all='ignore'):
            test = ks_2samp(a, b)
        result.update(kind='numeric', psi=psi(*count_bins(a, b)), ks=float(test.statistic), p_value=float(test.pvalue))
    else:
        a, b = count_present(reference['values']), count_present(current['values'])
        categories = list(a | b)
        if len(categories) > MAX_CATEGORIES:
            result['reason'] = (f"The two files have {len(categories):,} distinct values together. "
                                f"The limit is {MAX_CATEGORIES}.")
            return result
        result['reference']['count'], result['current']['count'] = a.total(), b.total()
        added = [value for value, _ in b.most_common() if value not in a]
        counts = [[side[value] for value in categories] for side in (a, b)]
        result.update(kind='categorical', psi=psi(*counts), new_values=added[:MAX_NEW], new_count=len(added))
    result['level'] = 'small' if result['psi'] < MODERATE else 'moderate' if result['psi'] < LARGE else 'large'
    return result


def count_bins(reference, current):
    """Counts of both files per tenth of the reference, plus a bin below its minimum and one above its maximum."""
    with np.errstate(all='ignore'):
        # Bins end at a value of the reference and include it, so a constant or 0/1 column gets a bin for each value
        cuts = np.unique([np.nextafter(reference.min(), -np.inf),
                          *np.quantile(reference, np.arange(1, 11) / 10, method='inverted_cdf')])
    return [np.bincount(np.searchsorted(cuts, values, side='left'), minlength=len(cuts) + 1)
            for values in (reference, current)]


def psi(reference, current):
    """Population stability index of two lists of counts over the same bins."""
    p, q = (np.maximum(np.array(counts) / np.sum(counts), MIN_SHARE) for counts in (reference, current))
    return float(np.sum((q - p) * np.log(q / p)))


def chart(reference, current, kind):
    """Chart data of a compared column, ready for JSON. None when a numeric range is too extreme to bin."""
    if kind == 'numeric':
        return ood.histogram({'reference': finite(reference), 'current': finite(current)})
    a, b = count_present(reference['values']), count_present(current['values'])
    rows = [{'value': value,
             'reference_count': a[value], 'reference_percent': 100 * a[value] / a.total(),
             'current_count': b[value], 'current_percent': 100 * b[value] / b.total()} for value in a | b]
    return {'rows': sorted(rows, key=lambda row: (-row['reference_count'], -row['current_count']))}

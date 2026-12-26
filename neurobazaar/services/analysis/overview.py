"""Describes the columns of any CSV file: types, missing values, statistics, correlations and chart data.

Values are compared as they are written in the file, so 1 and 1.0 are two distinct values.
"""
import re
from array import array
from collections import Counter
from datetime import datetime

import numpy as np

from .loader import InvalidResults, describe_rows, parse_score, read_csv

MISSING = ('', 'na', 'n/a', '#n/a', '<na>', 'nan', 'null', 'none')  # In any case, spaces around them ignored
DATE = re.compile(r'\d{4}-\d\d-\d\d([T ]\d\d:.+)?', re.ASCII)
NUMERIC_PERCENT = 80  # Share of the values that must be numbers in a numeric column
MAX_CATEGORIES = 50
TOP = 10
PREVIEW_ROWS = 20
BINS = 30
MAX_CORRELATED = 15
MAX_POINTS = 2000
MAX_OUTLIERS = 500


def load_table(file, max_rows, max_columns, max_cells):
    """Reads and describes a binary CSV file. A file that cannot be read whole raises InvalidResults."""
    return read_csv(file, lambda reader: _parse(reader, max_rows, max_columns, max_cells))


def read_rows(reader, max_rows, max_columns, max_cells):
    """The header, a name for each column that tells it apart, the rows as text, the line each ends at, and the blank lines."""
    header, rows, lines, uneven, blank_lines = None, [], array('q'), [], 0
    for row in reader:
        if not row:
            blank_lines += 1
        elif header is None:
            header = [name.strip() for name in row]
            if len(header) > max_columns:
                raise InvalidResults(f"The file has {len(header):,} columns. The limit is {max_columns:,}.")
        else:
            if len(rows) == max_rows:
                raise InvalidResults(f"The file has more than {max_rows:,} rows, which is the limit.")
            if (len(rows) + 1) * len(header) > max_cells:
                raise InvalidResults(f"The file has more than {max_cells:,} values (rows × columns), which is the limit.")
            if len(row) != len(header):
                uneven.append(len(rows))
            rows.append(tuple(row))
            lines.append(reader.line_num)
    if header is None:
        raise InvalidResults("The file is empty.")
    if not rows:
        raise InvalidResults("The file has a header but no data rows.")
    if uneven:
        raise InvalidResults(f"{describe_rows(uneven, lines)} with a different number of values than the header.")

    counts = Counter(header)
    return {
        'header': header,
        'names': [name if name and counts[name] == 1 else f"{name or 'unnamed'} (column {i + 1})"
                  for i, name in enumerate(header)],
        'rows': rows,
        'lines': lines,
        'blank_lines': blank_lines,
    }


def _parse(reader, *limits):
    data = read_rows(reader, *limits)
    rows = data['rows']
    return {
        'n_rows': len(rows),
        'duplicate_rows': len(rows) - len(set(rows)),
        'blank_lines': data['blank_lines'],
        'repeated_names': [name for name, count in Counter(data['header']).items() if name and count > 1],
        'preview': rows[:PREVIEW_ROWS],
        'columns': [{
            'name': name,
            **describe_column([row[i] for row in rows], data['lines']),
        } for i, name in enumerate(data['names'])],
    }


def is_date(text):
    try:
        return bool(DATE.fullmatch(text.strip()) and datetime.fromisoformat(text.strip()))
    except ValueError:
        return False


def infer_type(counts, present, n_numbers):
    if not present:
        return 'empty'
    if 100 * n_numbers >= NUMERIC_PERCENT * present:
        return 'numeric'
    if all(text.strip().lower() in ('true', 'false') for text in counts):
        return 'boolean'
    if all(is_date(text) for text in counts):
        return 'date'
    return 'categorical' if len(counts) <= min(MAX_CATEGORIES, present / 2) else 'text'


def count_present(values):
    """How often each text appears, without the missing values."""
    counts = Counter(values)
    for text in [text for text in counts if text.strip().lower() in MISSING]:
        del counts[text]
    return counts


def describe_column(values, lines):
    """One column of text. numbers has a float per row, NaN where there is none, and is None unless numeric."""
    counts = count_present(values)
    present = counts.total()
    parsed = {text: number for text in counts if not np.isnan(number := parse_score(text))}
    n_numbers = sum(counts[text] for text in parsed)
    result = {
        'type': infer_type(counts, present, n_numbers),
        'missing': len(values) - present,
        'missing_percent': 100 * (len(values) - present) / len(values),
        'distinct': len(counts),
        'notes': [],
        'numbers': None, 'non_finite': 0, 'stats': None, 'top': [], 'other': None,
    }
    if result['type'] == 'numeric':
        numbers = result['numbers'] = np.array([parsed.get(text, np.nan) for text in values])
        result['non_finite'] = int(np.isinf(numbers).sum())
        result['stats'] = summarize_numbers(numbers[np.isfinite(numbers)])
        if n_numbers < present:
            bad = [i for i, text in enumerate(values) if text in counts and text not in parsed]
            example = values[bad[0]]
            result['notes'].append(
                f"{describe_rows(bad, lines)} with a value that is not a number, such as "
                f"“{example[:40]}{'…' if len(example) > 40 else ''}”. "
                "Left out of the statistics, charts and correlations.")
        return result

    if n_numbers:
        result['notes'].append(f"{n_numbers:,} of {present:,} values are numbers. A numeric column needs at least "
                               f"{NUMERIC_PERCENT}%.")
    top = counts.most_common(TOP)
    result['top'] = [{'value': text, 'count': count} for text, count in top]
    if len(counts) > TOP:
        result['other'] = {'count': present - sum(count for _, count in top), 'distinct': len(counts) - TOP}
    return result


def summarize_numbers(values):
    """Statistics of finite numbers, or None without any. One that is undefined or overflows is None."""
    if not len(values):
        return None
    with np.errstate(all='ignore'):
        low, q1, median, q3, high = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
        low_fence, high_fence = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        std = np.nan if len(values) < 2 else 0 if low == high else values.std(ddof=1)
        result = {'min': low, 'q1': q1, 'median': median, 'q3': q3, 'max': high,
                  'mean': low if low == high else values.mean(), 'std': std,  # Constant: without rounding noise
                  'low_fence': low_fence, 'high_fence': high_fence}
    return {
        **{name: float(value) if np.isfinite(value) else None for name, value in result.items()},
        'count': len(values),
        'outliers': int(((values < low_fence) | (values > high_fence)).sum()),
    }


def numeric_columns(columns):
    return [column for column in columns if column['type'] == 'numeric']


def correlate(columns):
    """Pearson correlations of the first numeric columns. Each pair uses the rows where both are finite."""
    numeric = numeric_columns(columns)
    if len(numeric) < 2:
        return None
    shown = numeric[:MAX_CORRELATED]
    cells = {}
    for i, a in enumerate(shown):
        for j, b in enumerate(shown[:i + 1]):
            cells[i, j] = cells[j, i] = correlate_pair(a['numbers'], b['numbers'])
    names = [column['name'] for column in shown]
    return {
        'names': names,
        'rows': [{'name': name, 'cells': [cells[i, j] for j in range(len(shown))]} for i, name in enumerate(names)],
        'omitted': [column['name'] for column in numeric[MAX_CORRELATED:]],
    }


def complete_rows(a, b):
    complete = np.isfinite(a) & np.isfinite(b)
    return a[complete], b[complete]


def correlate_pair(a, b):
    a, b = complete_rows(a, b)
    value = None
    if len(a) and a.min() < a.max() and b.min() < b.max():
        with np.errstate(all='ignore'):
            value = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(value):  # The numbers are too large or too close together
            value = None
    return {'value': value, 'count': len(a), 'shade': round(50 * abs(value or 0))}


def histogram(values):
    """Counts per bin, or None without values or when their range is too extreme to bin."""
    if not len(values):
        return None
    try:
        with np.errstate(all='ignore'):
            count, edges = np.histogram(values, BINS)
    except ValueError:
        return None
    return {'edges': edges.tolist(), 'count': count.tolist()}


def describe_chart(column):
    """Histogram and box plot of a numeric column, bars of any other. None when there is nothing to draw."""
    if column['type'] != 'numeric':
        if column['distinct'] > TOP and column['top'][0]['count'] == 1:  # Every value is different
            return None
        return {'bars': column['top'], 'other': column['other']} if column['top'] else None
    values = column['numbers'][np.isfinite(column['numbers'])]
    result, stats = histogram(values), column['stats']
    if result is None or stats['low_fence'] is None or stats['high_fence'] is None:
        return None
    low, high = stats['low_fence'], stats['high_fence']
    inside = values[(values >= low) & (values <= high)]
    outliers = np.unique(values[(values < low) | (values > high)])
    drawn = outliers[np.unique(np.linspace(0, len(outliers) - 1, MAX_OUTLIERS).astype(int))] if len(outliers) else outliers
    return {
        **result,
        'box': [stats['q1'], stats['median'], stats['q3']],
        'whiskers': [min(float(inside.min()), stats['q1']), max(float(inside.max()), stats['q3'])],
        'outliers': drawn.tolist(),
        'outliers_omitted': len(outliers) - len(drawn),
    }


def sample_rows(total, limit):
    """Sorted positions of at most limit rows: a random sample that is the same on every visit."""
    if total <= limit:
        return np.arange(total)
    return np.sort(np.random.default_rng(0).choice(total, limit, replace=False))


def scatter(a, b):
    """Points of two numeric columns, or None when there is nothing to draw."""
    x, y = complete_rows(a['numbers'], b['numbers'])
    x_bins, y_bins = histogram(x), histogram(y)  # Only for ranges that can be drawn, also around a constant
    if x_bins is None or y_bins is None:
        return None
    total = len(x)
    kept = sample_rows(total, MAX_POINTS)
    x, y = x[kept], y[kept]
    return {
        'x': a['name'], 'y': b['name'], 'total': total,
        'x_range': [x_bins['edges'][0], x_bins['edges'][-1]],
        'y_range': [y_bins['edges'][0], y_bins['edges'][-1]],
        'points': np.column_stack([x, y]).tolist(),
    }

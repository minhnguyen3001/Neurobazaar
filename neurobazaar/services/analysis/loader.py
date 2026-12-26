"""Reads detector outputs from a CSV file. The format is documented in examples/README.md."""
import csv
import io
import re
from array import array

import numpy as np

LABELS = {'0': 0, 'false': 0, 'id': 0, '1': 1, 'true': 1, 'ood': 1}
BAD_LABEL = 2
SCORE_COLUMN = re.compile(r'ood_score(_.+)?')


class InvalidResults(Exception):
    """The file cannot be analyzed. Each argument is one problem to show to the user."""


def parse_label(text):
    return LABELS.get(text.strip().lower(), BAD_LABEL)


def parse_score(text):
    try:
        return float(text) if '_' not in text else np.nan  # float() accepts 1_000
    except ValueError:
        return np.nan


def describe_rows(bad_rows, lines):
    count = len(bad_rows)
    return f"{count:,} row{'s' if count > 1 else ''} (first at line {lines[bad_rows[0]]})"


def load_ood_results(file, max_rows, max_methods):
    """Returns (is_ood, {score column: scores}) from a binary CSV file."""
    try:
        # utf-8-sig: Excel starts its UTF-8 files with a byte order mark
        with io.TextIOWrapper(file, encoding='utf-8-sig', newline='') as text:
            return _parse(csv.reader(text, strict=True), max_rows, max_methods)
    except UnicodeDecodeError:
        raise InvalidResults("The file is not a CSV text file in UTF-8 encoding.")
    except csv.Error as e:
        raise InvalidResults(f"The file is not a valid CSV file: {e}.")


def _parse(reader, max_rows, max_methods):
    header = next((row for row in reader if row), None)
    if header is None:
        raise InvalidResults("The file is empty.")
    header = [name.strip() for name in header]
    methods = [name for name in header if SCORE_COLUMN.fullmatch(name)]
    problems = [f"Column {name} appears more than once."
                for name in dict.fromkeys(['is_ood', *methods]) if header.count(name) > 1]
    if 'is_ood' not in header:
        problems.append("Required column is_ood is missing.")
    if not methods:
        problems.append("There is no score column. Name it ood_score or ood_score_<method>.")
    if len(methods) > max_methods:
        problems.append(f"The file has {len(methods)} score columns. The limit is {max_methods}.")
    if problems:
        raise InvalidResults(*problems)

    label_index = header.index('is_ood')
    labels = array('b')
    columns = [(header.index(name), array('d')) for name in methods]
    lines = array('q')
    uneven = array('q')
    for row in reader:
        if not row:  # Blank line
            continue
        if len(lines) == max_rows:
            raise InvalidResults(f"The file has more than {max_rows:,} rows, which is the limit.")
        lines.append(reader.line_num)
        if len(row) != len(header):
            uneven.append(len(lines) - 1)
            continue
        labels.append(parse_label(row[label_index]))
        for index, values in columns:
            values.append(parse_score(row[index]))

    if not lines:
        raise InvalidResults("The file has a header but no data rows.")
    if uneven:
        raise InvalidResults(f"{describe_rows(uneven, lines)} do not have the same number of values as the header.")

    labels = np.array(labels)
    scores = {name: np.array(values) for name, (_, values) in zip(methods, columns)}
    bad = np.flatnonzero(labels == BAD_LABEL)
    if bad.size:
        problems.append(f"Column is_ood: {describe_rows(bad, lines)} with a missing or unknown label. "
                        "Use 0/1, true/false or id/ood.")
    elif labels.min() == labels.max():
        problems.append(f"Column is_ood contains only {'OOD' if labels[0] else 'ID'} rows. "
                        "The analysis needs both ID and OOD samples.")
    for name, values in scores.items():
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            problems.append(f"Column {name}: {describe_rows(bad, lines)} with a value that is missing "
                            "or not a finite number.")
    if problems:
        raise InvalidResults(*problems)
    return labels.astype(bool), scores

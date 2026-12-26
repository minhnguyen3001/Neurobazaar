"""Reads detector and classifier outputs from a CSV file. The format is documented in examples/README.md."""
import csv
import io
import re
from array import array

import numpy as np

LABELS = {'0': 0, 'false': 0, 'id': 0, '1': 1, 'true': 1, 'ood': 1}
BAD_LABEL = 2
SCORE_COLUMN = re.compile(r'ood_score(_.+)?')
PREDICTION_COLUMN = re.compile(r'y_pred(_.+)?')
CONFIDENCE_COLUMN = re.compile(r'confidence(_.+)?')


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


def read_csv(file, parse):
    """Calls parse with a CSV reader of a binary file. A file that is not CSV text raises InvalidResults."""
    try:
        # utf-8-sig: Excel starts its UTF-8 files with a byte order mark
        with io.TextIOWrapper(file, encoding='utf-8-sig', newline='') as text:
            return parse(csv.reader(text, strict=True))
    except UnicodeDecodeError:
        raise InvalidResults("The file is not a CSV text file in UTF-8 encoding.")
    except csv.Error as e:
        raise InvalidResults(f"The file is not a valid CSV file: {e}.")


def load_results(file, max_rows, max_methods, max_classes):
    """Reads the OOD and classification columns of a binary CSV file.

    Returns a dict:
    - ood: (is_ood, {score column: scores}), or None.
    - classification: {classes, y_true, models: {prediction column: labels}, excluded}, or None. Labels are
      indexes into classes, for the ID rows only. excluded is the number of OOD rows, None without is_ood.
    - problems: {ood, classification}, why each is None. A problem with the whole file raises InvalidResults.
    - confidence: {prediction column: confidences} for the same rows as classification. Empty without valid
      classification columns, or when a confidence column is invalid.
    - confidence_problems: why confidence is empty, or which models and columns it leaves out.
    """
    return read_csv(file, lambda reader: _parse(reader, max_rows, max_methods, max_classes))


def check_columns(header, label, columns, kind, names, limit):
    problems = [f"Column {name} appears more than once."
                for name in dict.fromkeys([label, *columns]) if header.count(name) > 1]
    if label not in header:
        problems.append(f"Column {label} is missing.")
    if not columns:
        problems.append(f"There is no {kind} column. Name it {names}.")
    if len(columns) > limit:
        problems.append(f"The file has {len(columns)} {kind} columns. The limit is {limit}.")
    return problems


def check_confidence_columns(header, models):
    """Returns the confidence column of each model that has one, and the models and columns without a partner."""
    names = {model: model.replace('y_pred', 'confidence', 1) for model in models}
    given = [name for name in dict.fromkeys(header) if CONFIDENCE_COLUMN.fullmatch(name)]
    if not given:
        return {}, ["There is no confidence column. Name it confidence for y_pred, or confidence_<model> for "
                    "y_pred_<model>."]
    unpaired = [f"Model {model} is unavailable, because there is no column {name}."
                for model, name in names.items() if name not in given]
    unpaired += [f"Column {name} is not used, because there is no column {name.replace('confidence', 'y_pred', 1)}."
                 for name in given if name not in names.values()]
    return {model: name for model, name in names.items() if name in given}, unpaired


def _parse(reader, max_rows, max_methods, max_classes):
    header = next((row for row in reader if row), None)
    if header is None:
        raise InvalidResults("The file is empty.")
    header = [name.strip() for name in header]
    methods = [name for name in header if SCORE_COLUMN.fullmatch(name)]
    models = [name for name in header if PREDICTION_COLUMN.fullmatch(name)]
    ood_problems = check_columns(header, 'is_ood', methods, 'score', 'ood_score or ood_score_<method>', max_methods)
    class_problems = check_columns(header, 'y_true', models, 'prediction', 'y_pred or y_pred_<model>', max_methods)
    if header.count('is_ood') > 1:
        class_problems.append("Column is_ood appears more than once, so the OOD rows to exclude are unknown.")
    paired, unpaired = check_confidence_columns(header, models)
    confidence_problems = [f"Column {name} appears more than once." for name in paired.values() if header.count(name) > 1]
    result = {'ood': None, 'classification': None, 'confidence': {},
              'confidence_problems': confidence_problems + unpaired,
              'problems': {'ood': ood_problems, 'classification': class_problems}}
    if ood_problems and class_problems:
        return result

    label_index = header.index('is_ood') if 'is_ood' in header else None
    labels = array('b')
    score_columns = [] if ood_problems else [(name, header.index(name), array('d')) for name in methods]
    class_columns = [] if class_problems else [(name, header.index(name), array('i')) for name in ['y_true', *models]]
    confidence_columns = [] if class_problems or confidence_problems else [
        (model, header.index(name), array('d')) for model, name in paired.items()]
    codes = {'': 0}  # Class names in order of appearance. 0 is a missing label, -1 a class past the limit.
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
        labels.append(0 if label_index is None else parse_label(row[label_index]))
        for _, index, values in score_columns + confidence_columns:
            values.append(parse_score(row[index]))
        for _, index, values in class_columns:
            name = '' if labels[-1] else row[index].strip()  # OOD rows are excluded below
            if len(codes) <= max_classes + 1:
                codes.setdefault(name, len(codes))
            values.append(codes.get(name, -1))

    if not lines:
        raise InvalidResults("The file has a header but no data rows.")
    if uneven:
        raise InvalidResults(f"{describe_rows(uneven, lines)} do not have the same number of values as the header.")

    labels = np.array(labels)
    bad = np.flatnonzero(labels == BAD_LABEL)
    if bad.size:
        problem = (f"Column is_ood: {describe_rows(bad, lines)} with a missing or unknown label. "
                   "Use 0/1, true/false or id/ood.")
        for problems in (ood_problems, class_problems):
            problems.append(problem)
    elif labels.min() == labels.max() and label_index is not None:
        problem = f"Column is_ood contains only {'OOD' if labels[0] else 'ID'} rows. "
        ood_problems.append(problem + "The analysis needs both ID and OOD samples.")
        if labels[0]:
            class_problems.append(problem + "Classification metrics need ID samples.")

    scores = {name: np.array(values) for name, _, values in score_columns}
    for name, values in scores.items():
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            ood_problems.append(f"Column {name}: {describe_rows(bad, lines)} with a value that is missing "
                                "or not a finite number.")
    if not ood_problems:
        result['ood'] = labels.astype(bool), scores

    used = labels == 0
    columns = {name: np.array(values) for name, _, values in class_columns}
    for name, values in columns.items():
        bad = np.flatnonzero(used & (values == 0))
        if bad.size:
            class_problems.append(f"Column {name}: {describe_rows(bad, lines)} with a missing class label.")
    if len(codes) > max_classes + 1:
        class_problems.append(f"y_true and the prediction columns have more than {max_classes} distinct classes, which "
                              "is the limit. They must hold class labels, not scores or probabilities.")
    if not class_problems:
        del codes['']
        # Whole numbers in numeric order, anything else in text order
        numeric = all(name.isdecimal() for name in codes)
        classes = sorted(codes, key=lambda name: (len(name) if numeric else 0, name))
        index_of = np.zeros(len(codes) + 1, dtype=np.int64)
        index_of[[codes[name] for name in classes]] = np.arange(len(classes))
        models = {name: index_of[values[used]] for name, values in columns.items()}
        result['classification'] = {
            'classes': classes,
            'y_true': models.pop('y_true'),
            'models': models,
            'excluded': None if label_index is None else int((~used).sum()),
        }

    confidence = {model: np.array(values) for model, _, values in confidence_columns}
    for model, values in confidence.items():
        bad = np.flatnonzero(used & ~((values >= 0) & (values <= 1)))
        if bad.size:
            confidence_problems.append(f"Column {paired[model]}: {describe_rows(bad, lines)} with a value that is "
                                       "missing or not a number from 0 to 1.")
    result['confidence_problems'] = confidence_problems + unpaired
    if not class_problems and not confidence_problems:
        result['confidence'] = {model: values[used] for model, values in confidence.items()}
    return result

"""Puts the results of several files side by side, and tells whether the files hold the same samples."""
from .calibration import summarize_confidence
from .classification import count_matrix, summarize_model
from .ood import summarize


def ood_rows(results, inverted):
    is_ood, scores = results['ood']
    return [{'name': name, 'inverted': name in inverted, **summarize(is_ood, values, name in inverted)}
            for name, values in scores.items()]


def classification_rows(results):
    data, rows = results['classification'], []
    for name, predicted in data['models'].items():
        confidence = results['confidence'].get(name)
        rows.append({
            'name': name, 'n_samples': len(predicted),
            **summarize_model(count_matrix(data['y_true'], predicted, len(data['classes']))),
            'ece': None if confidence is None else summarize_confidence(predicted == data['y_true'], confidence)['ece'],
        })
    return rows


def index_samples(samples, id_only):
    """({sample_id: (is_ood, y_true)}, why the ids cannot identify the samples or None), of all rows or the ID rows."""
    if samples['problem']:
        return {}, samples['problem']
    rows = [(name, (is_ood, y_true)) for name, is_ood, y_true
            in zip(samples['ids'], samples['is_ood'].tolist(), samples['y_true']) if not (id_only and is_ood)]
    empty = sum(not name for name, _ in rows)
    if empty:
        return {}, f"{empty:,} row{'s' if empty > 1 else ''} without a sample_id"
    index = dict(rows)
    repeated = len(rows) - len(index)
    if repeated:
        return {}, f"{repeated:,} row{'s' if repeated > 1 else ''} that repeat{'' if repeated > 1 else 's'} an earlier sample_id"
    return index, None


def compare_samples(first, other):
    """Compares two results of index_samples. Returns the status, and the reasons when it is not 'same samples'."""
    unknown = [f"{file} has {problem}." for file, (_, problem) in (('The first file', first), ('This file', other))
               if problem]
    if unknown:
        return {'status': 'cannot tell', 'reasons': unknown}
    first, other = first[0], other[0]
    shared = [(first[name], other[name]) for name in first.keys() & other.keys()]
    counts = {
        'of the first file {} not in this file': len(first) - len(shared),
        'of this file {} not in the first file': len(other) - len(shared),
        'in both files {} a different is_ood': sum(a[0] != b[0] for a, b in shared),
        'in both files {} a different y_true': sum(bool(a[1] and b[1]) and a[1] != b[1] for a, b in shared),
    }
    reasons = []
    for text, count in counts.items():
        if count:
            verb = ('has' if count == 1 else 'have') if 'different' in text else ('is' if count == 1 else 'are')
            reasons.append(f"{count:,} sample{'s' if count > 1 else ''} {text.format(verb)}.")
    return {'status': 'different samples' if reasons else 'same samples', 'reasons': reasons}

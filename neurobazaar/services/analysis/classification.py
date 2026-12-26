"""Classification metrics. Each class is scored one-vs-rest, also when there are only two.

Macro and weighted averages cover the classes with at least one actual sample, so models that are
compared on the same samples are averaged over the same classes. Undefined values count as 0.
"""
import numpy as np


def count_matrix(actual, predicted, n_classes):
    """Confusion matrix of class indexes: rows are actual, columns are predicted."""
    return np.bincount(actual * n_classes + predicted, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def class_metrics(matrix):
    correct, support, predicted = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
    return {
        'precision': correct / np.maximum(predicted, 1),
        'recall': correct / np.maximum(support, 1),
        'f1': 2 * correct / np.maximum(support + predicted, 1),
    }


def summarize_model(matrix):
    support = matrix.sum(axis=1)
    present = support > 0
    result = {'accuracy': float(np.trace(matrix) / support.sum())}
    for name, values in class_metrics(matrix).items():
        result[f'macro_{name}'] = float(values[present].mean())
        result[f'weighted_{name}'] = float(np.average(values, weights=support))
    result['balanced_accuracy'] = result['macro_recall']
    return result


def describe_classes(matrix, classes):
    """One row per class for the tables, without classes that are neither actual nor predicted.

    Precision, recall and row percentages are None where they would divide by zero.
    """
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    shown = np.flatnonzero(support + predicted)
    metrics = class_metrics(matrix)
    return [{
        'name': classes[i],
        'support': int(support[i]),
        'share': float(100 * support[i] / support.sum()),
        'precision': float(metrics['precision'][i]) if predicted[i] else None,
        'recall': float(metrics['recall'][i]) if support[i] else None,
        'f1': float(metrics['f1'][i]),
        'cells': [{
            'count': int(matrix[i, j]),
            'percent': float(100 * matrix[i, j] / support[i]) if support[i] else None,
            'correct': bool(i == j),
        } for j in shown],
    } for i in shown]

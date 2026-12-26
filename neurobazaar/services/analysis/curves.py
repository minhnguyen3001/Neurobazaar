"""ROC and precision-recall curves of each class against all the others, from a classifier's class probabilities.

A class that no row has, or that every row has, has no curves: its values are None and are left out of the averages.
"""
import numpy as np

from .ood import average_precision, count_curve, thin_curve


def describe_curves(y_true, probabilities, classes):
    """One row per class index in probabilities, and the plain mean over the classes that have values, or None."""
    rows = []
    for i in sorted(probabilities):
        positive = y_true == i
        n_positive = int(positive.sum())
        row = {'index': i, 'name': classes[i], 'positives': n_positive, 'prevalence': n_positive / len(y_true),
               'auroc': None, 'average_precision': None}
        if 0 < n_positive < len(y_true):
            _, tp, fp = count_curve(positive, probabilities[i])
            row['auroc'] = float(np.trapezoid(tp / tp[-1], fp / fp[-1]))
            row['average_precision'] = average_precision(tp, fp)
        rows.append(row)
    defined = [row for row in rows if row['auroc'] is not None]
    return rows, {'count': len(defined), **{key: float(np.mean([row[key] for row in defined]))
                                            for key in ('auroc', 'average_precision')}} if defined else None


def curve_points(positive, probability):
    """Chart data for one class with both positive and negative rows, ready for JSON."""
    _, tp, fp = count_curve(positive, probability)
    kept = thin_curve(tp, fp, 0)
    return {'tp': tp[kept].tolist(), 'fp': fp[kept].tolist(), 'omitted': len(tp) - len(kept)}

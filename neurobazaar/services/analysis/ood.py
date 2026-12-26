"""OOD detection metrics. OOD is the positive class: a sample is flagged when score >= threshold,
or score <= threshold for inverted methods, where a higher score means in-distribution."""
import numpy as np

MAX_POINTS = 500
BINS = 30


def count_curve(positive, scores):
    """Distinct scores in descending order, with the true and false positives at score >= threshold.

    Entry 0 is the threshold above every score, where nothing is flagged.
    """
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    last_of_tie = np.append(np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1)
    tp = np.cumsum(positive[order])[last_of_tie]
    fp = last_of_tie + 1 - tp
    return np.append(np.inf, ranked[last_of_tie]), np.append(0, tp), np.append(0, fp)


def average_precision(tp, fp):
    return float(np.sum(np.diff(tp) * tp[1:] / (tp[1:] + fp[1:])) / tp[-1])


def index_at_95_tpr(tp):
    return int(np.argmax(tp * 100 >= tp[-1] * 95))  # In integers, so exactly 95% counts


def summarize(is_ood, scores, inverted):
    if inverted:
        scores = -scores
    _, tp, fp = count_curve(is_ood, scores)
    _, id_tp, id_fp = count_curve(~is_ood, -scores)
    n_ood, n_id = int(tp[-1]), int(fp[-1])
    return {
        'auroc': float(np.trapezoid(tp / n_ood, fp / n_id)),
        'aupr_out': average_precision(tp, fp),
        'aupr_in': average_precision(id_tp, id_fp),
        'fpr95': float(fp[index_at_95_tpr(tp)] / n_id),
        'n_id': n_id,
        'n_ood': n_ood,
        'prevalence': n_ood / (n_id + n_ood),
    }


def thin_curve(tp, fp, keep):
    """Indexes of about MAX_POINTS curve points, always with both ends and `keep`."""
    if len(tp) <= MAX_POINTS:
        return np.arange(len(tp))
    # Even steps along TPR + FPR, so a rare class keeps its steps too
    progress = tp / tp[-1] + fp / fp[-1]
    steps = np.searchsorted(progress, np.linspace(0, progress[-1], MAX_POINTS))
    return np.union1d(steps, [keep])


def histogram(groups):
    """Density of each named group of values over shared bins, or None when their range is too extreme to bin."""
    try:
        with np.errstate(all='ignore'):
            edges = np.histogram_bin_edges(np.concatenate(list(groups.values())), BINS)
            result = {'edges': edges.tolist()}
            for name, group in groups.items():
                count = np.histogram(group, edges)[0]
                density = count / len(group) / np.diff(edges)
                if not np.isfinite(density).all():
                    return None
                result[f'{name}_count'] = count.tolist()
                result[f'{name}_density'] = density.tolist()
    except ValueError:
        return None
    return result


def analyze_method(is_ood, scores, inverted):
    """Chart data for one method, ready for JSON. Thresholds are in the units of the file."""
    sign = -1 if inverted else 1
    thresholds, tp, fp = count_curve(is_ood, sign * scores)
    start = index_at_95_tpr(tp)
    kept = thin_curve(tp, fp, start)
    return {
        'inverted': inverted,
        'points': {
            'threshold': [None, *(sign * thresholds[kept[1:]]).tolist()],
            'tp': tp[kept].tolist(),
            'fp': fp[kept].tolist(),
        },
        'start': int(np.searchsorted(kept, start)),
        'omitted': len(tp) - len(kept),
        'histogram': histogram({'id': scores[~is_ood], 'ood': scores[is_ood]}),
    }

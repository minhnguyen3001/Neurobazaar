"""Calibration metrics of top-label confidence: the probability a model gives to the class it predicts.

Bins have equal width and include their upper edge; the first one also includes 0.
"""
import numpy as np

from .ood import count_curve

BINS = 15
EDGES = np.arange(BINS + 1) / BINS  # Not linspace: i / 15 is exactly the number that a file's 0.2 or 0.6 parses to
THRESHOLDS = [0, 0.5, 0.7, 0.9, 0.95, 0.99]


def bin_totals(correct, confidence):
    """Samples, correct samples and summed confidence per bin."""
    index = np.searchsorted(EDGES[1:-1], confidence, side='left')
    return [np.bincount(index, weights, BINS) for weights in (None, correct, confidence)]


def summarize_confidence(correct, confidence):
    count, n_correct, summed = bin_totals(correct, confidence)
    gaps = np.abs(summed - n_correct)  # Per bin: samples * |mean confidence - accuracy|
    accuracy, mean_confidence = float(correct.mean()), float(confidence.mean())
    gap = mean_confidence - accuracy
    shown = round(gap, 4)  # As on the page, so rounding noise gets no verdict
    _, tp, fp = count_curve(correct, confidence)
    return {
        'accuracy': accuracy,
        'mean_confidence': mean_confidence,
        'gap': gap,
        'verdict': 'over-confident' if shown > 0 else 'under-confident' if shown < 0 else 'no gap',
        'ece': float(gaps.sum() / len(confidence)),
        'mce': float((gaps / np.maximum(count, 1)).max()),
        'brier': float(np.mean((confidence - correct) ** 2)),
        'auroc': float(np.trapezoid(tp / tp[-1], fp / fp[-1])) if tp[-1] and fp[-1] else None,
    }


def describe_model(correct, confidence):
    """Reliability bins and selective prediction for one model, ready for JSON."""
    bins = []
    for i, (count, right, summed) in enumerate(zip(*bin_totals(correct, confidence))):
        wrong = count - right
        bins.append({
            'low': float(EDGES[i]),
            'high': float(EDGES[i + 1]),
            'count': int(count),
            'correct': int(right),
            'incorrect': int(wrong),
            'confidence': float(summed / count) if count else None,
            'accuracy': float(right / count) if count else None,
            'gap': float((summed - right) / count) if count else None,
            'correct_density': float(right * BINS / max(correct.sum(), 1)),
            'incorrect_density': float(wrong * BINS / max((~correct).sum(), 1)),
        })
    retained = []
    for threshold in THRESHOLDS:
        kept = correct[confidence >= threshold]
        retained.append({
            'threshold': threshold,
            'count': len(kept),
            'coverage': len(kept) / len(correct),
            'accuracy': float(kept.mean()) if len(kept) else None,
        })
    return {'bins': bins, 'retained': retained}

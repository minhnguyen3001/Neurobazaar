"""Regenerates classification_synthetic.csv: python examples/make_classification.py"""
import csv
import pathlib
import random

CLASSES = ['class_a', 'class_b', 'class_c', 'class_d']
COUNTS = [240, 100, 45, 15]
ACCURACY = {'y_pred_model_a': [0.95, 0.8, 0.6, 0.3], 'y_pred_model_b': [0.85, 0.82, 0.78, 0.7]}

rng = random.Random(42)
confidence_rng = random.Random(43)  # Separate, so the labels do not depend on the confidences


def calibrated_confidence(is_correct):
    # If p ~ Beta(5, 1) and a prediction is correct with probability p, then these are p given the outcome
    return max(confidence_rng.betavariate(5 + is_correct, 2 - is_correct), 0.25)


with open(pathlib.Path(__file__).with_name('classification_synthetic.csv'), 'w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample_id', 'y_true', *ACCURACY, 'confidence_model_a', 'confidence_model_b'])
    for i, actual in enumerate(rng.sample(range(4), 400, counts=COUNTS)):
        others = [name for name in CLASSES if name != CLASSES[actual]]
        predictions = [CLASSES[actual] if rng.random() < accuracy[actual] else rng.choice(others)
                       for accuracy in ACCURACY.values()]
        model_a, model_b = (calibrated_confidence(name == CLASSES[actual]) for name in predictions)
        # The fourth root pushes model_a towards 1, which makes it overconfident
        writer.writerow([f'synthetic-{i:03d}', CLASSES[actual], *predictions, f'{model_a ** 0.25:.4f}', f'{model_b:.4f}'])

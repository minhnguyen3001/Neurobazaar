"""Regenerates classification_synthetic.csv: python examples/make_classification.py"""
import csv
import pathlib
import random

CLASSES = ['class_a', 'class_b', 'class_c', 'class_d']
COUNTS = [240, 100, 45, 15]
ACCURACY = {'y_pred_model_a': [0.95, 0.8, 0.6, 0.3], 'y_pred_model_b': [0.85, 0.82, 0.78, 0.7]}

rng = random.Random(42)
with open(pathlib.Path(__file__).with_name('classification_synthetic.csv'), 'w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample_id', 'y_true', *ACCURACY])
    for i, actual in enumerate(rng.sample(range(4), 400, counts=COUNTS)):
        others = [name for name in CLASSES if name != CLASSES[actual]]
        predictions = [CLASSES[actual] if rng.random() < accuracy[actual] else rng.choice(others)
                       for accuracy in ACCURACY.values()]
        writer.writerow([f'synthetic-{i:03d}', CLASSES[actual], *predictions])

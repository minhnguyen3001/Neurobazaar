"""Regenerates ood_scores_synthetic.csv: python examples/make_ood_scores.py"""
import csv
import pathlib
import random

rng = random.Random(42)
with open(pathlib.Path(__file__).with_name('ood_scores_synthetic.csv'), 'w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample_id', 'is_ood', 'ood_score_msp', 'ood_score_energy'])
    for i in range(400):
        is_ood = int(i >= 300)
        msp = rng.betavariate(4, 2.5) if is_ood else rng.betavariate(7, 1.5)
        energy = rng.gauss(-7.5, 2.2) if is_ood else rng.gauss(-12, 2)
        writer.writerow([f'synthetic-{i:03d}', is_ood, f'{msp:.4f}', f'{energy:.4f}'])

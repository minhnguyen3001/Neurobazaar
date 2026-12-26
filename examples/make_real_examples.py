"""Builds example files from real datasets that ship with scikit-learn. Run from the project root:

    python examples/make_real_examples.py

Sources and method are described in examples/README.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.datasets import load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

OUTPUT = Path(__file__).parent / 'data'
UNSEEN_DIGITS = (7, 8, 9)


def digits_results():
    """Real models trained on digits 0-6, evaluated on held-out images of 0-6 and on all of 7-9 (OOD)."""
    pixels, digits = load_digits(return_X_y=True)
    index = np.arange(len(digits))
    unseen = np.isin(digits, UNSEEN_DIGITS)
    train, held_out = train_test_split(index[~unseen], test_size=0.4, stratify=digits[~unseen], random_state=0)
    test = np.sort(np.concatenate([held_out, index[unseen]]))
    x = pixels / 16  # Pixel values run from 0 to 16

    logreg = LogisticRegression(max_iter=2000).fit(x[train], digits[train])
    forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(x[train], digits[train])
    neighbors = NearestNeighbors(n_neighbors=10).fit(x[train])

    columns = {'sample_id': [f'digit_{i}' for i in test], 'y_true': digits[test], 'is_ood': unseen[test].astype(int)}
    class_probabilities = {}
    for name, model in (('logreg', logreg), ('forest', forest)):
        probabilities = model.predict_proba(x[test])
        columns[f'y_pred_{name}'] = model.classes_[probabilities.argmax(axis=1)]
        columns[f'confidence_{name}'] = probabilities.max(axis=1)
        for i, digit in enumerate(model.classes_):
            class_probabilities[f'probability_{name}:{digit}'] = probabilities[:, i]
    # The three OOD scores all come from the digits the models were trained on
    columns['ood_score_msp'] = columns['confidence_logreg']  # Higher means in-distribution
    columns['ood_score_energy'] = -logsumexp(logreg.decision_function(x[test]), axis=1)
    columns['ood_score_knn'] = neighbors.kneighbors(x[test])[0][:, -1]  # Distance to the 10th neighbor
    features = pd.DataFrame(pixels[test].astype(int), columns=[f'pixel_{i}' for i in range(pixels.shape[1])])
    return pd.concat([pd.DataFrame(columns), features, pd.DataFrame(class_probabilities)], axis=1)


def wine():
    """Chemical measurements of 178 wines from three cultivars."""
    table = load_wine(as_frame=True).frame
    table['cultivar'] = 'cultivar_' + (table.pop('target') + 1).astype(str)
    return table


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    for name, table in (('digits_results.csv', digits_results()), ('wine.csv', wine())):
        table.to_csv(OUTPUT / name, index=False)
        print(f'{OUTPUT / name}: {len(table)} rows, {len(table.columns)} columns')

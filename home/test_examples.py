"""The real-data example files, and the helpers other tests use to load them."""
import functools
import io

from django.conf import settings
from django.test import SimpleTestCase

from examples.make_real_examples import digits_results, wine
from neurobazaar.services.analysis.loader import load_results
from neurobazaar.services.analysis.ood import summarize
from neurobazaar.services.analysis.overview import load_table


@functools.cache
def digits_table():
    return digits_results()


def digits_csv():
    return digits_table().to_csv(index=False).encode()


def classification_only_csv():
    """The in-distribution rows without the OOD columns: 506 rows."""
    table = digits_table()
    table = table[table['is_ood'] == 0]
    return table.drop(columns=[c for c in table if c == 'is_ood' or c.startswith('ood_score')]).to_csv(index=False).encode()


class ExampleTests(SimpleTestCase):
    def test_digits_file_supports_every_analysis(self):
        results = load_results(io.BytesIO(digits_csv()), 10**6, 20, 100, 10**6)
        self.assertEqual(results['problems'], {'ood': [], 'classification': []})
        self.assertEqual((results['confidence_problems'], results['probability_problems']), ([], []))
        self.assertLessEqual(len(digits_table().columns), settings.ANALYSIS_MAX_COLUMNS)  # Fits the other pages
        is_ood, scores = results['ood']
        self.assertEqual((int((~is_ood).sum()), int(is_ood.sum())), (506, 533))
        for name, values in scores.items():
            self.assertGreater(summarize(is_ood, values, name == 'ood_score_msp')['auroc'], 0.9, name)
        self.assertEqual(sorted(results['classification']['models']), ['y_pred_forest', 'y_pred_logreg'])
        # The unseen digits are never predicted correctly, because no model was trained on them
        unseen = digits_table().query('is_ood == 1')
        self.assertFalse((unseen['y_pred_logreg'] == unseen['y_true']).any())

    def test_wine_file_loads(self):
        content = wine().to_csv(index=False).encode()
        table = load_table(io.BytesIO(content), 10**6, 100, 10**6)
        self.assertEqual(len(table['columns']), 14)
        self.assertEqual(table['columns'][-1]['name'], 'cultivar')

import io
import json
import os
from unittest import mock

import numpy as np
from django.conf import settings
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from sklearn.metrics import average_precision_score, roc_auc_score

from home import views
from home.tests import AppTestCase
from neurobazaar.services.analysis.loader import InvalidResults, load_ood_results
from neurobazaar.services.analysis.ood import analyze_method, count_curve, summarize, thin_curve

EXAMPLE = settings.BASE_DIR / 'examples' / 'ood_scores_synthetic.csv'


def summary(labels, scores, inverted=False):
    return summarize(np.array(labels, dtype=bool), np.array(scores, dtype=float), inverted)


class MetricTests(SimpleTestCase):
    def test_hand_computed_values(self):
        # Descending: 4 OOD, 3 ID, 2 OOD, 1 ID
        result = summary([0, 1, 0, 1], [1, 2, 3, 4])
        self.assertAlmostEqual(result['auroc'], 3 / 4)  # 3 of 4 pairs ranked correctly
        self.assertAlmostEqual(result['aupr_out'], 0.5 * 1 + 0.5 * 2 / 3)
        self.assertAlmostEqual(result['aupr_in'], 0.5 * 1 + 0.5 * 2 / 3)
        self.assertEqual(result['fpr95'], 0.5)
        self.assertEqual((result['n_id'], result['n_ood'], result['prevalence']), (2, 2, 0.5))

    def test_perfect_separation(self):
        result = summary([0, 0, 1, 1], [1, 2, 3, 4])
        self.assertEqual([result[k] for k in ('auroc', 'aupr_out', 'aupr_in', 'fpr95')], [1, 1, 1, 0])

    def test_inverted_direction(self):
        self.assertEqual(summary([1, 1, 0, 0], [1, 2, 3, 4])['auroc'], 0)
        result = summary([1, 1, 0, 0], [1, 2, 3, 4], inverted=True)
        self.assertEqual((result['auroc'], result['fpr95']), (1, 0))

    def test_ties_are_one_threshold(self):
        # Score 2 is shared by one OOD and one ID sample
        result = summary([0, 1, 0, 1], [1, 2, 2, 3])
        self.assertAlmostEqual(result['auroc'], 3.5 / 4)
        self.assertAlmostEqual(result['aupr_out'], 0.5 * 1 + 0.5 * 2 / 3)
        constant = summary([0, 1, 0, 0], [5, 5, 5, 5])
        self.assertEqual((constant['auroc'], constant['aupr_out'], constant['aupr_in'], constant['fpr95']),
                         (0.5, 0.25, 0.75, 1))

    def test_fpr95_uses_a_real_threshold(self):
        # 20 OOD samples: 19 found is exactly 95%, the last one ranks below every ID sample
        labels = [1] * 19 + [0] * 4 + [1]
        self.assertEqual(summary(labels, range(24, 0, -1))['fpr95'], 0)
        # 10 OOD samples: 9 found is only 90%, so all 10 are needed
        labels = [1] * 9 + [0] * 4 + [1]
        self.assertEqual(summary(labels, range(14, 0, -1))['fpr95'], 1)

    def test_heavy_imbalance(self):
        # One OOD sample ranked third among 1000 ID samples
        labels = np.zeros(1001, dtype=bool)
        labels[2] = True
        result = summary(labels, np.arange(1001, 0, -1))
        self.assertAlmostEqual(result['auroc'], 0.998)
        self.assertAlmostEqual(result['aupr_out'], 1 / 3)
        self.assertAlmostEqual(result['fpr95'], 0.002)

    def test_agrees_with_scikit_learn(self):
        rng = np.random.default_rng(0)
        labels = rng.random(2000) < 0.1
        scores = np.round(rng.normal(size=2000) + labels, 1)  # Rounded to create ties
        result = summary(labels, scores)
        self.assertAlmostEqual(result['auroc'], roc_auc_score(labels, scores))
        self.assertAlmostEqual(result['aupr_out'], average_precision_score(labels, scores))
        self.assertAlmostEqual(result['aupr_in'], average_precision_score(~labels, -scores))

    def test_thinned_points_are_true_counts(self):
        rng = np.random.default_rng(1)
        labels = rng.random(5000) < 0.01
        scores = rng.normal(size=5000) + labels
        for inverted in (False, True):
            with self.subTest(inverted=inverted):
                result = analyze_method(labels, scores, inverted)
                points = result['points']
                self.assertLessEqual(len(points['tp']), 501)
                self.assertEqual(result['omitted'], 5001 - len(points['tp']))
                self.assertEqual((points['threshold'][0], points['tp'][0], points['fp'][0]), (None, 0, 0))
                self.assertEqual((points['tp'][-1], points['fp'][-1]), (labels.sum(), (~labels).sum()))
                for t, tp, fp in list(zip(points['threshold'], points['tp'], points['fp']))[1:]:
                    flagged = scores <= t if inverted else scores >= t
                    self.assertEqual((tp, fp), ((flagged & labels).sum(), (flagged & ~labels).sum()))
                start = result['start']
                self.assertGreaterEqual(points['tp'][start], 0.95 * labels.sum())
                self.assertEqual(points['fp'][start] / (~labels).sum(),
                                 summarize(labels, scores, inverted)['fpr95'])

    def test_short_curves_are_kept_whole(self):
        _, tp, fp = count_curve(np.array([True, False, True]), np.array([3., 2., 1.]))
        self.assertEqual(thin_curve(tp, fp, 1).tolist(), [0, 1, 2, 3])

    def test_histogram_is_a_density_over_shared_bins(self):
        rng = np.random.default_rng(2)
        labels = np.arange(1000) < 10
        histogram = analyze_method(labels, rng.normal(size=1000), False)['histogram']
        width = np.diff(histogram['edges'])
        self.assertAlmostEqual((width * histogram['id_density']).sum(), 1)
        self.assertAlmostEqual((width * histogram['ood_density']).sum(), 1)
        self.assertEqual((sum(histogram['id_count']), sum(histogram['ood_count'])), (990, 10))

    def test_extreme_scores_stay_valid_json(self):
        labels = np.array([False, True])
        for scores in ([-1.7e308, 1.7e308], [1e16, 1e16 + 2], [0, 5e-324], [7, 7]):
            with self.subTest(scores=scores):
                json.dumps(analyze_method(labels, np.array(scores, dtype=float), False), allow_nan=False)


class LoaderTests(SimpleTestCase):
    def load(self, text, max_rows=100, max_methods=3):
        content = text if isinstance(text, bytes) else text.encode()
        return load_ood_results(io.BytesIO(content), max_rows, max_methods)

    def test_accepted_labels_and_columns(self):
        is_ood, scores = self.load(
            '\ufeffsample_id,is_ood,ood_score,ood_score_msp,note\n'
            'a,0,1,-2e3,"x,y"\nb,1,2,.5,\nc,TRUE,3,1,\nd,False,4,1,\ne,id,5,1,\nf,OOD,6,1,\n\n')
        self.assertEqual(is_ood.tolist(), [False, True, True, False, False, True])
        self.assertEqual(list(scores), ['ood_score', 'ood_score_msp'])
        self.assertEqual(scores['ood_score'].tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(scores['ood_score_msp'][0], -2000)

    def test_problems_are_reported(self):
        cases = {
            'empty': ('', ['empty']),
            'no rows': ('is_ood,ood_score\n', ['no data rows']),
            'binary': (b'PK\x03\x04\xff\xfe\x00', ['UTF-8']),
            'nul bytes': (b'is_ood,ood_score\n0,1\n1,\x002\n', ['ood_score', '1 row']),
            'unclosed quote': ('is_ood,ood_score\n0,"1\n1,2\n', ['not a valid CSV']),
            'no label column': ('ood_score\n1\n', ['is_ood']),
            'no score column': ('is_ood,score\n1,1\n', ['ood_score']),
            'duplicate column': ('is_ood,ood_score,ood_score\n0,1,2\n', ['ood_score', 'more than once']),
            'bad labels': ('is_ood,ood_score\n0,1\n,2\nmaybe,3\n1,4\n', ['is_ood', '2 rows', 'line 3']),
            'bad scores': ('is_ood,ood_score,ood_score_b\n0,,1\n1,nan,1\n1,inf,1\n1,x,1\n1,1_0,1\n1,1e999,y\n',
                           ['ood_score: 6 rows', 'ood_score_b: 1 row']),
            'only id': ('is_ood,ood_score\n0,1\n0,2\n', ['is_ood', 'both']),
            'only ood': ('is_ood,ood_score\n1,1\n', ['is_ood', 'both']),
            'uneven rows': ('is_ood,ood_score\n0,1\n1,2,3\n1\n', ['2 rows', 'number of values']),
            'too many rows': ('is_ood,ood_score\n' + '0,1\n' * 101, ['100']),
            'too many methods': ('is_ood,' + ','.join(f'ood_score_{i}' for i in range(4)) + '\n', ['4', '3']),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name), self.assertRaises(InvalidResults) as caught:
                self.load(text)
            for part in expected:
                self.assertIn(part, ' '.join(caught.exception.args))

    def test_row_limit_is_inclusive(self):
        self.assertEqual(len(self.load('is_ood,ood_score\n0,1\n1,2\n', max_rows=2)[0]), 2)


class AnalysisViewTests(AppTestCase):
    def get(self, user, dataset, **params):
        if user:
            self.client.force_login(user)
        return self.client.get(reverse('dataset_analysis', args=[dataset.UUID]), params)

    def test_access(self):
        content = EXAMPLE.read_bytes()
        private = self.make_dataset(content=content)
        public = self.make_dataset('public', content=content)
        self.assertEqual(self.get(None, private).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.owner, private).status_code, 200)
        self.assertEqual(self.get(self.other, public).status_code, 200)

    def test_example_renders(self):
        dataset = self.make_dataset(content=EXAMPLE.read_bytes())
        response = self.get(self.owner, dataset, method='ood_score_msp', invert='ood_score_msp')
        self.assertContains(response, 'id="ood-data"')
        self.assertEqual([m['name'] for m in response.context['methods']], ['ood_score_msp', 'ood_score_energy'])
        msp, energy = response.context['methods']
        self.assertTrue(msp['inverted'] and msp['selected'])
        self.assertTrue(0.5 < msp['auroc'] < energy['auroc'] < 1)
        self.assertEqual(response.context['chart']['method'], 'ood_score_msp')
        # Without the toggle the same scores point the wrong way
        plain = self.get(self.owner, dataset).context['methods'][0]
        self.assertAlmostEqual(plain['auroc'], 1 - msp['auroc'])

    def test_unknown_parameters_fall_back_to_the_first_method(self):
        response = self.get(self.owner, self.make_dataset(content=EXAMPLE.read_bytes()), method='x', invert='y')
        self.assertEqual(response.context['chart']['method'], 'ood_score_msp')

    def test_column_names_are_escaped(self):
        name = 'ood_score_</script><script>alert(1)</script>'
        response = self.get(self.owner, self.make_dataset(content=f'is_ood,{name}\n0,1\n1,2\n'.encode()))
        self.assertEqual(response.context['chart']['method'], name)
        self.assertNotContains(response, '<script>alert(1)')

    def test_problems_are_shown(self):
        self.assertContains(self.get(self.owner, self.make_dataset()), 'is_ood')
        missing = self.make_dataset()
        os.remove(os.path.join(self.dir, str(missing.UUID)))
        self.assertContains(self.get(self.owner, missing), 'not found')
        with mock.patch.object(views, 'getDataStoreManager') as manager:
            manager.return_value.getDatastore.return_value = None
            self.assertContains(self.get(self.owner, missing), 'not available')
            manager.return_value.getDatastore.return_value = mock.Mock(getDataset=mock.Mock(side_effect=OSError))
            self.assertContains(self.get(self.owner, missing), 'could not be read')

    @override_settings(ANALYSIS_MAX_ROWS=10)
    def test_row_limit_setting(self):
        self.assertContains(self.get(self.owner, self.make_dataset(content=EXAMPLE.read_bytes())), 'more than 10 rows')

    def test_analyze_button_only_for_csv(self):
        table = self.make_dataset('public', name='Scores.CSV')
        other = self.make_dataset('public', name='scores.zip')
        self.client.force_login(self.other)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, reverse('dataset_analysis', args=[table.UUID]))
        self.assertNotContains(response, reverse('dataset_analysis', args=[other.UUID]))

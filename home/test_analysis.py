import io
import json
import os
from unittest import mock

import numpy as np
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score)

from home import views
from home.test_examples import classification_only_csv, digits_csv, digits_table
from home.tests import AppTestCase
from neurobazaar.services.analysis.calibration import describe_model, summarize_confidence
from neurobazaar.services.analysis.classification import count_matrix, describe_classes, summarize_model
from neurobazaar.services.analysis.curves import curve_points, describe_curves
from neurobazaar.services.analysis.loader import InvalidResults, load_results
from neurobazaar.services.analysis.ood import analyze_method, count_curve, summarize, thin_curve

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
        results = load_results(io.BytesIO(content), max_rows, max_methods, 3, 1000)
        if results['ood'] is None:
            raise InvalidResults(*results['problems']['ood'])
        return results['ood']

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


class ClassificationMetricTests(SimpleTestCase):
    def test_hand_computed_values(self):
        # Classes a, b, c, d. d is predicted once and never actual; c is actual and never predicted.
        actual = np.array([0, 0, 0, 0, 1, 1, 2])
        predicted = np.array([0, 0, 0, 1, 1, 3, 0])
        matrix = count_matrix(actual, predicted, 4)
        self.assertEqual(matrix.tolist(), [[3, 1, 0, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]])
        result = summarize_model(matrix)
        # Precision 3/4, 1/2, 0 (never predicted); recall 3/4, 1/2, 0; F1 the same. d is not averaged.
        self.assertAlmostEqual(result['accuracy'], 4 / 7)
        self.assertAlmostEqual(result['balanced_accuracy'], 1.25 / 3)
        for name in ('precision', 'recall', 'f1'):
            self.assertAlmostEqual(result[f'macro_{name}'], 1.25 / 3)
            self.assertAlmostEqual(result[f'weighted_{name}'], (4 * 0.75 + 2 * 0.5) / 7)

        a, b, c, d = describe_classes(matrix, ['a', 'b', 'c', 'd'])
        self.assertEqual((a['name'], a['support'], a['precision'], a['recall'], a['f1']), ('a', 4, 0.75, 0.75, 0.75))
        self.assertEqual([(cell['count'], cell['percent']) for cell in a['cells']], [(3, 75), (1, 25), (0, 0), (0, 0)])
        self.assertEqual((c['precision'], c['recall'], c['f1']), (None, 0, 0))
        self.assertEqual((d['support'], d['precision'], d['recall'], d['f1']), (0, 0, None, 0))
        self.assertEqual([cell['percent'] for cell in d['cells']], [None] * 4)

    def test_classes_only_other_models_use_are_left_out(self):
        rows = describe_classes(count_matrix(np.array([0, 2]), np.array([0, 0]), 3), ['a', 'b', 'c'])
        self.assertEqual([row['name'] for row in rows], ['a', 'c'])
        self.assertEqual([len(row['cells']) for row in rows], [2, 2])

    def test_agrees_with_scikit_learn(self):
        rng = np.random.default_rng(3)
        for n_actual in (2, 6):
            with self.subTest(n_actual=n_actual):
                actual = rng.integers(0, n_actual, 5000) * rng.integers(0, 2, 5000)  # Imbalanced
                predicted = np.where(rng.random(5000) < 0.6, actual, rng.integers(0, 8, 5000))
                predicted[predicted == 1] = 0  # Class 1 is never predicted
                matrix = count_matrix(actual, predicted, 8)
                np.testing.assert_array_equal(matrix, confusion_matrix(actual, predicted, labels=range(8)))
                result = summarize_model(matrix)
                self.assertAlmostEqual(result['accuracy'], accuracy_score(actual, predicted))
                present = np.unique(actual)
                for average in ('macro', 'weighted'):
                    expected = precision_recall_fscore_support(
                        actual, predicted, labels=present, average=average, zero_division=0)
                    for name, value in zip(('precision', 'recall', 'f1'), expected):
                        self.assertAlmostEqual(result[f'{average}_{name}'], value)
                self.assertAlmostEqual(result['balanced_accuracy'],
                                       precision_recall_fscore_support(actual, predicted, labels=present,
                                                                       average='macro', zero_division=0)[1])
                expected = precision_recall_fscore_support(
                    actual, predicted, labels=range(8), average=None, zero_division=0)
                rows = describe_classes(matrix, [str(i) for i in range(8)])
                self.assertEqual(len(rows), 8)
                for name, values in zip(('precision', 'recall', 'f1', 'support'), expected):
                    np.testing.assert_allclose([row[name] or 0 for row in rows], values)

    def test_balanced_accuracy_agrees_with_scikit_learn(self):
        rng = np.random.default_rng(4)
        actual, predicted = rng.integers(0, 4, (2, 1000))
        self.assertAlmostEqual(summarize_model(count_matrix(actual, predicted, 4))['balanced_accuracy'],
                               balanced_accuracy_score(actual, predicted))


class ClassificationLoaderTests(SimpleTestCase):
    def load(self, text, max_rows=100):
        return load_results(io.BytesIO(text.encode()), max_rows, 3, 3, 1000)

    def labels(self, text):
        """The labels of each column, decoded."""
        data = self.load(text)['classification']
        return {name: [data['classes'][code] for code in codes]
                for name, codes in {'y_true': data['y_true'], **data['models']}.items()}

    def test_labels_are_stripped_and_case_sensitive(self):
        self.assertEqual(self.labels('y_pred,y_true,y_pred_b\ncat, cat ,Cat\nx y,cat,cat\n'), {
            'y_true': ['cat', 'cat'], 'y_pred': ['cat', 'x y'], 'y_pred_b': ['Cat', 'cat']})

    def test_whole_numbers_are_in_numeric_order(self):
        self.assertEqual(self.load('y_true,y_pred\n10,9\n2,2\n')['classification']['classes'], ['2', '9', '10'])

    def test_mixed_file_uses_only_id_rows(self):
        text = 'is_ood,ood_score,y_true,y_pred\n0,1,a,a\n1,5,,\nid,2,b,a\nood,6,junk,other\n'
        results = self.load(text)
        self.assertEqual(results['problems'], {'ood': [], 'classification': []})
        self.assertEqual(results['ood'][0].tolist(), [False, True, False, True])
        self.assertEqual(results['classification']['classes'], ['a', 'b'])
        self.assertEqual(results['classification']['excluded'], 2)
        self.assertEqual(self.labels(text), {'y_true': ['a', 'b'], 'y_pred': ['a', 'a']})

    def test_a_problem_in_one_group_keeps_the_other(self):
        cases = {
            # name: (file, available group, words in the other group's problems)
            'no y_pred': ('is_ood,ood_score,y_true\n0,1,a\n1,2,a\n', 'ood', ['no prediction column', 'y_pred_<model>']),
            'no y_true': ('is_ood,ood_score,y_pred\n0,1,a\n1,2,a\n', 'ood', ['y_true is missing']),
            'no classification': ('is_ood,ood_score\n0,1\n1,2\n', 'ood', ['y_true is missing', 'no prediction column']),
            'empty labels': ('is_ood,ood_score,y_true,y_pred,y_pred_b\n0,1,,a,a\n1,2,,,\n0,1, ,a,\n', 'ood',
                             ['y_true: 2 rows (first at line 2)', 'y_pred_b: 1 row (first at line 4)']),
            'duplicate y_true': ('is_ood,ood_score,y_true,y_true,y_pred\n0,1,a,a,a\n1,2,a,a,a\n', 'ood',
                                 ['y_true appears more than once']),
            'too many models': ('is_ood,ood_score,y_true,y_pred_a,y_pred_b,y_pred_c,y_pred_d\n0,1,a,a,a,a,a\n1,2,a,a,a,a,a\n',
                                'ood', ['4 prediction columns', 'limit is 3']),
            'too many classes': ('is_ood,ood_score,y_true,y_pred\n0,1,a,b\n1,2,,\n0,1,c,d\n0,1,e,\n', 'ood',
                                 ['more than 3 distinct classes', 'y_pred: 1 row (first at line 5)']),
            'no score': ('is_ood,y_true,y_pred\n0,a,a\n1,,\n', 'classification', ['no score column']),
            'only scores': ('ood_score,y_true,y_pred\n1,a,a\n', 'classification', ['is_ood is missing']),
            'bad scores': ('is_ood,ood_score,y_true,y_pred\n0,x,a,a\n1,2,,\n', 'classification', ['ood_score: 1 row']),
            'only id': ('is_ood,ood_score,y_true,y_pred\n0,1,a,a\n', 'classification', ['only ID rows']),
        }
        for name, (text, available, expected) in cases.items():
            other = 'ood' if available == 'classification' else 'classification'
            with self.subTest(name):
                results = self.load(text)
                self.assertIsNotNone(results[available])
                self.assertEqual(results['problems'][available], [])
                self.assertIsNone(results[other])
                for part in expected:
                    self.assertIn(part, ' '.join(results['problems'][other]))

    def test_unknown_rows_to_exclude_block_classification(self):
        cases = {
            'bad is_ood': ('is_ood,y_true,y_pred\n0,a,a\nmaybe,a,a\n', 'is_ood: 1 row (first at line 3)'),
            'duplicate is_ood': ('is_ood,is_ood,y_true,y_pred\n0,1,a,a\n', 'is_ood appears more than once'),
            'only ood': ('is_ood,y_true,y_pred\n1,a,a\n', 'only OOD rows'),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name):
                results = self.load(text)
                self.assertIsNone(results['classification'])
                self.assertIn(expected, ' '.join(results['problems']['classification']))

    def test_class_limit_is_inclusive(self):
        self.assertEqual(len(self.load('y_true,y_pred\na,b\nc,c\n')['classification']['classes']), 3)

    def test_file_level_problems(self):
        for text, expected in (('y_true,y_pred\n', 'no data rows'), ('y_true,y_pred\na\n', 'number of values')):
            with self.subTest(text), self.assertRaisesRegex(InvalidResults, expected):
                self.load(text)


class CalibrationMetricTests(SimpleTestCase):
    def test_hand_computed_values(self):
        # 0.9 and 0.92 share the bin (13/15, 14/15]; 0.5 is alone in (7/15, 8/15]
        correct = np.array([True, False, True, False])
        confidence = np.array([0.9, 0.92, 0.5, 0.1])
        result = summarize_confidence(correct, confidence)
        self.assertAlmostEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['mean_confidence'], 0.605)
        self.assertAlmostEqual(result['gap'], 0.105)
        self.assertEqual(result['verdict'], 'over-confident')
        self.assertAlmostEqual(result['ece'], (2 * 0.41 + 0.5 + 0.1) / 4)
        self.assertAlmostEqual(result['mce'], 0.5)
        self.assertAlmostEqual(result['brier'], (0.01 + 0.8464 + 0.25 + 0.01) / 4)
        self.assertAlmostEqual(result['auroc'], 0.5)  # Pairs won: 0.9 > 0.1 and 0.5 > 0.1

    def test_gap_direction(self):
        self.assertEqual(summarize_confidence(np.array([True, True]), np.array([0.6, 0.8]))['verdict'],
                         'under-confident')
        exact = summarize_confidence(np.array([True, True, False]), np.array([1., 1., 0.]))
        self.assertEqual((exact['gap'], exact['verdict'], exact['ece'], exact['brier']), (0, 'no gap', 0, 0))

    def test_bins_include_their_upper_edge(self):
        cases = {0: 0, 1e-300: 0, 1 / 15: 0, np.nextafter(1 / 15, 1): 1, 0.2: 2, 0.2001: 3, 0.4: 5, 0.6: 8,
                 0.8: 11, np.nextafter(1, 0): 14, 1: 14}
        for confidence, expected in cases.items():
            with self.subTest(confidence=confidence):
                bins = describe_model(np.array([True]), np.array([float(confidence)]))['bins']
                self.assertEqual([i for i, row in enumerate(bins) if row['count']], [expected])
        self.assertEqual((len(bins), bins[0]['low'], bins[14]['high']), (15, 0, 1))
        self.assertEqual((bins[0]['confidence'], bins[0]['accuracy'], bins[0]['gap']), (None, None, None))

    def test_every_edge_belongs_to_the_bin_below(self):
        bins = describe_model(np.ones(15, dtype=bool), np.arange(1, 16) / 15)['bins']
        self.assertEqual([row['count'] for row in bins], [1] * 15)

    def test_auroc_is_undefined_for_one_outcome(self):
        for correct in (True, False):
            self.assertIsNone(summarize_confidence(np.array([correct] * 2), np.array([0.2, 0.7]))['auroc'])

    def test_retained_samples(self):
        # A confidence equal to the threshold is kept
        rows = describe_model(np.array([False, True, False, True]), np.array([0, 0.5, 0.7, 0.95]))['retained']
        self.assertEqual([(row['threshold'], row['count'], row['coverage'], row['accuracy']) for row in rows], [
            (0, 4, 1, 0.5), (0.5, 3, 0.75, 2 / 3), (0.7, 2, 0.5, 0.5), (0.9, 1, 0.25, 1), (0.95, 1, 0.25, 1),
            (0.99, 0, 0, None)])

    def test_agrees_with_brute_force(self):
        rng = np.random.default_rng(5)
        confidence = np.round(rng.beta(4, 1.5, 3000), 2)  # Rounded to hit edges and create ties
        correct = rng.random(3000) < confidence ** 2
        result, detail = summarize_confidence(correct, confidence), describe_model(correct, confidence)
        gaps, total = [], 0
        for i, row in enumerate(detail['bins']):
            inside = [(c, k) for c, k in zip(confidence.tolist(), correct.tolist())
                      if (i / 15 < c or i == 0) and c <= (i + 1) / 15]
            self.assertEqual((row['count'], row['correct']), (len(inside), sum(k for _, k in inside)))
            self.assertEqual(row['incorrect'], row['count'] - row['correct'])
            if inside:
                mean, accuracy = (sum(column) / len(inside) for column in zip(*inside))
                self.assertAlmostEqual(row['confidence'], mean)
                self.assertAlmostEqual(row['accuracy'], accuracy)
                self.assertAlmostEqual(row['gap'], mean - accuracy)
                gaps.append(abs(mean - accuracy))
                total += len(inside) * gaps[-1]
        self.assertAlmostEqual(result['ece'], total / 3000)
        self.assertAlmostEqual(result['mce'], max(gaps))
        self.assertAlmostEqual(result['brier'], brier_score_loss(correct, confidence))
        self.assertAlmostEqual(result['auroc'], roc_auc_score(correct, confidence))
        for name in ('correct', 'incorrect'):
            self.assertAlmostEqual(sum(row[f'{name}_density'] for row in detail['bins']) / 15, 1)

    def test_one_outcome_stays_valid_json(self):
        detail = describe_model(np.array([True]), np.array([1.]))
        json.dumps(detail, allow_nan=False)
        self.assertEqual([row['incorrect_density'] for row in detail['bins']], [0] * 15)


class ConfidenceLoaderTests(SimpleTestCase):
    def load(self, text):
        return load_results(io.BytesIO(text.encode()), 100, 3, 3, 1000)

    def test_columns_are_paired_by_suffix(self):
        results = self.load('confidence_b,y_true,y_pred,y_pred_b,confidence\n0,a,a,a,1\n.25,a,a,a,5e-1\n')
        self.assertEqual({name: values.tolist() for name, values in results['confidence'].items()},
                         {'y_pred': [1, 0.5], 'y_pred_b': [0, 0.25]})
        self.assertEqual(results['confidence_problems'], [])

    def test_only_id_rows_are_used(self):
        results = self.load('is_ood,ood_score,y_true,y_pred,confidence\n0,1,a,a,.5\n1,2,,,\n1,3,,,7\n0,4,a,b,.6\n')
        self.assertEqual(results['confidence']['y_pred'].tolist(), [0.5, 0.6])
        self.assertEqual(results['confidence_problems'], [])

    def test_missing_partners_are_reported_and_do_not_block(self):
        results = self.load('y_true,y_pred_a,y_pred_b,confidence_a,confidence_c\na,a,a,.5,x\n')
        self.assertEqual(list(results['confidence']), ['y_pred_a'])
        self.assertEqual(results['confidence_problems'], [
            'Model y_pred_b is unavailable, because there is no column confidence_b.',
            'Column confidence_c is not used, because there is no column y_pred_c.'])

    def test_problems_block_only_the_confidence_analysis(self):
        header = 'is_ood,ood_score,y_true,y_pred,y_pred_b,confidence,confidence_b\n'
        cases = {
            'bad values': (header + '0,1,a,a,a,,.5\n1,2,,,,,\n0,1,a,a,a,nan,.5\n0,1,a,a,a,inf,.5\n0,1,a,a,a,x,.5\n'
                           '0,1,a,a,a,-0.1,.5\n0,1,a,a,a,1.01,.5\n0,1,a,a,a,95%,1_0\n0,1,a,a,a,1,1\n',
                           ['confidence: 7 rows (first at line 2)', 'confidence_b: 1 row (first at line 9)']),
            'duplicate': (header.replace('confidence_b', 'confidence') + '0,1,a,a,a,.5,.5\n1,2,,,,,\n',
                          ['confidence appears more than once']),
            'no column': ('is_ood,ood_score,y_true,y_pred\n0,1,a,a\n1,2,,\n', ['There is no confidence column']),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name):
                results = self.load(text)
                self.assertEqual(results['confidence'], {})
                self.assertIsNotNone(results['ood'])
                self.assertIsNotNone(results['classification'])
                self.assertEqual(results['problems'], {'ood': [], 'classification': []})
                for part in expected:
                    self.assertIn(part, ' '.join(results['confidence_problems']))

    def test_needs_valid_classification_but_not_ood(self):
        self.assertEqual(self.load('y_true,y_pred,confidence\n,a,.5\n')['confidence'], {})
        no_labels = self.load('is_ood,ood_score,confidence\n0,1,.5\n1,2,.5\n')
        self.assertEqual(no_labels['confidence'], {})
        self.assertIn('no column y_pred.', no_labels['confidence_problems'][0])
        bad_scores = self.load('is_ood,ood_score,y_true,y_pred,confidence\n0,x,a,a,.5\n1,1,,,\n')
        self.assertIsNone(bad_scores['ood'])
        self.assertEqual(list(bad_scores['confidence']), ['y_pred'])


class ClassCurveTests(SimpleTestCase):
    def describe(self, y_true, probability, n_classes=2):
        y_true = np.array(y_true)
        return describe_curves(y_true, {0: np.array(probability, dtype=float)}, list('abc')[:n_classes])

    def test_hand_computed_values_with_ties(self):
        # Descending: a at .9, then a and b tied at .5, then b at .1
        rows, macro = self.describe([0, 0, 1, 1], [0.9, 0.5, 0.5, 0.1])
        self.assertAlmostEqual(rows[0]['auroc'], 3.5 / 4)  # A tied pair counts half
        self.assertAlmostEqual(rows[0]['average_precision'], 0.5 * 1 + 0.5 * 2 / 3)
        self.assertEqual((rows[0]['name'], rows[0]['positives'], rows[0]['prevalence']), ('a', 2, 0.5))
        self.assertEqual(macro, {'count': 1, 'auroc': rows[0]['auroc'], 'average_precision': rows[0]['average_precision']})

    def test_equal_probabilities_are_random(self):
        rows, _ = self.describe([0, 1, 1, 1], [0.2] * 4)
        self.assertEqual((rows[0]['auroc'], rows[0]['average_precision']), (0.5, 0.25))

    def test_undefined_classes_are_left_out_of_the_averages(self):
        y_true = np.array([0, 0, 1])
        rows, macro = describe_curves(y_true, {2: np.array([.1, .2, .3]), 0: np.array([.9, .8, .1]),
                                               1: np.array([.1, .2, .1])}, ['a', 'b', 'c'])
        self.assertEqual([row['name'] for row in rows], ['a', 'b', 'c'])
        self.assertEqual((rows[2]['positives'], rows[2]['auroc'], rows[2]['average_precision']), (0, None, None))
        self.assertEqual((rows[0]['auroc'], rows[1]['auroc']), (1, 0.25))
        self.assertEqual((macro['count'], macro['auroc']), (2, 0.625))

    def test_only_one_class(self):
        rows, macro = self.describe([0, 0], [0.4, 0.6], 1)
        self.assertEqual((rows[0]['auroc'], rows[0]['average_precision'], macro), (None, None, None))

    def test_curve_points(self):
        self.assertEqual(curve_points(np.array([True, True, False, False]), np.array([.9, .5, .5, .1])),
                         {'tp': [0, 1, 2, 2], 'fp': [0, 0, 1, 2], 'omitted': 0})
        rng = np.random.default_rng(0)
        long = curve_points(rng.random(5000) < 0.1, rng.random(5000))
        self.assertEqual(len(long['tp']) + long['omitted'], 5001)
        self.assertLessEqual(len(long['tp']), 501)

    def test_example_agrees_with_scikit_learn(self):
        data = load_results(io.BytesIO(digits_csv()), 10**6, 20, 100, 10**6)
        table = digits_table().query('is_ood == 0')
        for model in ('logreg', 'forest'):
            rows, macro = describe_curves(data['classification']['y_true'], data['probabilities'][f'y_pred_{model}'],
                                          data['classification']['classes'])
            self.assertEqual([row['name'] for row in rows], list('0123456'))
            for row in rows:
                positive, values = table['y_true'] == int(row['name']), table[f'probability_{model}:{row["name"]}']
                self.assertAlmostEqual(row['auroc'], roc_auc_score(positive, values), places=12)
                self.assertAlmostEqual(row['average_precision'], average_precision_score(positive, values), places=12)
            self.assertAlmostEqual(macro['auroc'], np.mean([row['auroc'] for row in rows]))


class ProbabilityLoaderTests(SimpleTestCase):
    def load(self, text, max_cells=1000):
        return load_results(io.BytesIO(text.encode()), 100, 3, 3, max_cells)

    def values(self, results):
        """{prediction column: {class name: probabilities}}"""
        return {model: {results['classification']['classes'][i]: values.tolist() for i, values in columns.items()}
                for model, columns in results['probabilities'].items()}

    def test_columns_are_paired_by_model_and_class(self):
        results = self.load('probability_m: b ,y_true,y_pred,y_pred_m,probability:b,probability:a,probability_m:a\n'
                            '0,a,a,a,.1,.8,1\n1,b,a,b,.2,.9,5e-1\n')
        self.assertEqual(self.values(results), {'y_pred': {'a': [.8, .9], 'b': [.1, .2]},
                                                'y_pred_m': {'a': [1, .5], 'b': [0, 1]}})
        self.assertEqual(results['probability_problems'], [])

    def test_colons_in_models_and_classes(self):
        results = self.load('y_true,y_pred_m:1,probability_m:1:a:b,probability_m:1:c\na:b,c,.5,.4\n')
        self.assertEqual(self.values(results), {'y_pred_m:1': {'a:b': [.5], 'c': [.4]}})
        # Class b:c of model m, or class c of model m:b
        results = self.load('y_true,y_pred_m,y_pred_m:b,probability_m:b:c\nc,b:c,c,.5\n')
        self.assertEqual(results['probabilities'], {})
        self.assertIn('Column probability_m:b:c is ambiguous', results['probability_problems'][0])

    def test_only_id_rows_are_used(self):
        results = self.load('is_ood,ood_score,y_true,y_pred,probability:a,probability:b\n0,1,a,a,.5,.6\n1,2,,,,7\n0,4,b,b,.6,.4\n')
        self.assertEqual(self.values(results), {'y_pred': {'a': [.5, .6], 'b': [.6, .4]}})
        self.assertEqual(results['probability_problems'], [])

    def test_incomplete_and_unused_columns_do_not_block_other_models(self):
        results = self.load('y_true,y_pred,y_pred_b,y_pred_c,probability:a,probability:b,probability:z,probability_b:a,'
                            'probability_x:a\na,a,a,a,.5,.5,x,.5,x\nb,a,a,b,.5,.5,x,.5,x\n')
        self.assertEqual(self.values(results), {'y_pred': {'a': [.5, .5], 'b': [.5, .5]}})
        self.assertEqual(results['probability_problems'], [
            'Model y_pred_b has no curves, because these classes have no probability column: b.',
            'Model y_pred_c is unavailable, because it has no probability column.',
            'Not used, because the file has no such class: probability:z.',
            'Not used, because the file has no prediction column for them: probability_x:a.'])

    def test_a_class_that_only_another_model_predicts_is_not_needed(self):
        results = self.load('y_true,y_pred,y_pred_b,probability:a\na,a,c,.5\n')
        self.assertEqual(self.values(results), {'y_pred': {'a': [.5]}})

    def test_problems_block_only_the_curves(self):
        header = 'is_ood,ood_score,y_true,y_pred,confidence,probability:a,probability:b\n'
        cases = {
            'bad values': (header + '0,1,a,a,1,,.5\n1,2,,,,,\n0,1,b,a,1,nan,.5\n0,1,a,a,1,inf,.5\n0,1,a,a,1,x,.5\n'
                           '0,1,a,a,1,-0.1,.5\n0,1,a,a,1,1.01,.5\n0,1,a,a,1,95%,1_0\n0,1,a,a,1,1,1\n', 1000,
                           ['Column probability:a: 7 rows (first at line 2)', 'Column probability:b: 1 row (first at line 9)']),
            'duplicate': (header.replace('probability:b', 'probability: a') + '0,1,a,a,1,.5,.5\n1,2,,,,,\n', 1000,
                          ['Column probability: a repeats class a of model y_pred']),
            'no column': ('is_ood,ood_score,y_true,y_pred,confidence\n0,1,a,a,1\n1,2,,,\n', 1000,
                          ['There is no probability column']),
            'too many values': (header + '0,1,a,a,1,.5,.5\n1,2,,,,,\n0,1,b,a,1,.5,.5\n', 5, ['more than 5 values']),
        }
        for name, (text, max_cells, expected) in cases.items():
            with self.subTest(name):
                results = self.load(text, max_cells)
                self.assertEqual(results['probabilities'], {})
                self.assertEqual(len(results['probability_problems']), len(expected))
                for part, problem in zip(expected, results['probability_problems']):
                    self.assertIn(part, problem)
                self.assertIsNotNone(results['ood'])
                self.assertEqual(list(results['confidence']), ['y_pred'])
                self.assertEqual((results['problems'], results['confidence_problems']), ({'ood': [], 'classification': []}, []))

    def test_cell_limit_is_inclusive(self):
        text = 'y_true,y_pred,probability:a,probability:b\na,a,.5,.5\nb,a,.5,.5\n'
        self.assertEqual(list(self.load(text, 4)['probabilities']), ['y_pred'])
        self.assertEqual(self.load(text, 3)['probabilities'], {})

    def test_needs_valid_classification(self):
        for text in ('y_true,y_pred,probability:a\n,a,.5\n', 'is_ood,ood_score,probability:a\n0,1,.5\n1,2,.5\n'):
            self.assertEqual(self.load(text)['probabilities'], {})


class AnalysisViewTests(AppTestCase):
    def get(self, user, dataset, **params):
        if user:
            self.client.force_login(user)
        return self.client.get(reverse('dataset_analysis', args=[dataset.UUID]), params)

    def test_access(self):
        content = digits_csv()
        private = self.make_dataset(content=content)
        public = self.make_dataset('public', content=content)
        self.assertEqual(self.get(None, private).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.owner, private).status_code, 200)
        self.assertEqual(self.get(self.other, public).status_code, 200)

    def test_example_renders(self):
        dataset = self.make_dataset(content=digits_csv())
        response = self.get(self.owner, dataset, method='ood_score_msp', invert='ood_score_msp')
        self.assertContains(response, 'id="ood-data"')
        self.assertEqual([m['name'] for m in response.context['methods']], ['ood_score_msp', 'ood_score_energy', 'ood_score_knn'])
        msp, energy, _ = response.context['methods']
        self.assertTrue(msp['inverted'] and msp['selected'])
        self.assertTrue(0.9 < msp['auroc'] < 1 and 0.9 < energy['auroc'] < 1)
        self.assertEqual(response.context['chart']['method'], 'ood_score_msp')
        # Without the toggle the same scores point the wrong way
        plain = self.get(self.owner, dataset).context['methods'][0]
        self.assertAlmostEqual(plain['auroc'], 1 - msp['auroc'])

    def test_unknown_parameters_fall_back_to_the_first_method(self):
        response = self.get(self.owner, self.make_dataset(content=digits_csv()), method='x', invert='y')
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
        self.assertContains(self.get(self.owner, self.make_dataset(content=digits_csv())), 'more than 10 rows')

    def test_analyze_button_only_for_csv(self):
        table = self.make_dataset('public', name='Scores.CSV')
        other = self.make_dataset('public', name='scores.zip')
        self.client.force_login(self.other)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, reverse('dataset_analysis', args=[table.UUID]))
        self.assertNotContains(response, reverse('dataset_analysis', args=[other.UUID]))

    def test_classification_example_renders(self):
        response = self.get(self.owner, self.make_dataset(content=classification_only_csv()),
                            model='y_pred_forest')
        self.assertEqual([m['name'] for m in response.context['models']], ['y_pred_logreg', 'y_pred_forest'])
        self.assertTrue(response.context['models'][1]['selected'])
        self.assertContains(response, '<h1 class="h2 mb-0">Results Analysis</h1>', html=True)
        self.assertContains(response, 'All 506 rows are used')
        self.assertContains(response, 'Column is_ood is missing')
        self.assertNotContains(response, 'id="ood-data"')
        self.assertNotContains(response, 'cannot be analyzed')

    def test_mixed_file_shows_both_and_keeps_every_selection(self):
        content = (b'is_ood,ood_score_a,ood_score_b,y_true,y_pred_a,y_pred_b\n'
                   b'0,1,1,cat,cat,cat\n0,2,2,dog,cat,fox\n1,3,3,,,\n')
        response = self.get(self.owner, self.make_dataset(content=content),
                            method='ood_score_b', invert='ood_score_b', model='y_pred_b')
        self.assertContains(response, 'id="ood-data"')
        self.assertContains(response, '2 ID rows are used')
        self.assertContains(response, '1 OOD row is excluded')
        self.assertContains(response, 'fox')
        self.assertContains(response, 'n/a')
        # One form, so submitting either section sends the selections of both
        html = response.content.decode()
        form = html.split('<form method="get">')[1].split('</form>')[0]
        for name, value in (('method', 'ood_score_b'), ('invert', 'ood_score_b'), ('model', 'y_pred_b')):
            self.assertRegex(form, f'name="{name}" value="{value}"[^>]* checked>')

    def test_half_present_group_is_explained(self):
        content = b'is_ood,ood_score,y_true\n0,1,a\n1,2,a\n'
        response = self.get(self.owner, self.make_dataset(content=content))
        self.assertContains(response, 'id="ood-data"')
        self.assertContains(response, 'There is no prediction column')
        self.assertNotContains(response, 'cannot be analyzed')

    def test_class_names_are_escaped(self):
        content = b'y_true,y_pred_<b>\n<script>alert(1)</script>,x\n'
        response = self.get(self.owner, self.make_dataset(content=content))
        self.assertContains(response, '&lt;script&gt;alert(1)')
        self.assertNotContains(response, '<script>alert(1)')
        self.assertNotContains(response, 'y_pred_<b>')

    @override_settings(ANALYSIS_MAX_CLASSES=2)
    def test_class_limit_setting(self):
        response = self.get(self.owner, self.make_dataset(content=classification_only_csv()))
        self.assertContains(response, 'more than 2 distinct classes')
        self.assertContains(response, 'cannot be analyzed')

    def test_confidence_example_renders(self):
        response = self.get(self.owner, self.make_dataset(content=classification_only_csv()), model='y_pred_forest')
        logreg, forest = response.context['confidence_models']
        # The forest is right far more often than its own probabilities claim
        self.assertEqual((forest['name'], forest['verdict'], forest['selected']), ('y_pred_forest', 'under-confident', True))
        self.assertGreater(forest['ece'], 2 * logreg['ece'])
        self.assertEqual(logreg['accuracy'], response.context['models'][0]['accuracy'])
        self.assertEqual(response.context['calibration']['model'], 'y_pred_forest')
        self.assertContains(response, 'id="calibration-data"')
        self.assertContains(response, 'does not prove that a prediction is correct')
        self.assertContains(response, '>Reliability bins<')

    def test_bad_confidence_keeps_the_other_analyses(self):
        content = b'is_ood,ood_score,y_true,y_pred,confidence\n0,1,a,a,2\n1,2,,,\n'
        response = self.get(self.owner, self.make_dataset(content=content))
        self.assertContains(response, 'id="ood-data"')
        self.assertContains(response, 'id="classification-heading"')
        self.assertContains(response, 'Column confidence: 1 row (first at line 2)')
        self.assertNotContains(response, 'id="calibration-data"')
        self.assertNotContains(response, 'id="calibration-heading"')

    def test_selected_model_without_confidence_is_explained(self):
        dataset = self.make_dataset(content=b'y_true,y_pred_<b>,y_pred_c,confidence_<b>\na,a,a,1\na,a,b,1\n')
        response = self.get(self.owner, dataset, model='y_pred_c')
        self.assertContains(response, 'Model y_pred_c is unavailable')
        self.assertContains(response, 'has no confidence column')
        self.assertContains(response, 'id="calibration-heading"')
        self.assertNotContains(response, 'id="calibration-data"')
        response = self.get(self.owner, dataset)
        self.assertContains(response, 'id="calibration-data"')
        self.assertContains(response, 'n/a')  # AUROC: every prediction is correct
        self.assertNotContains(response, 'y_pred_<b>')

    def test_class_curves(self):
        dataset = self.make_dataset(content=digits_csv())
        response = self.get(self.owner, dataset, model='y_pred_forest', **{'class': '3'})
        self.assertContains(response, 'id="curve-data"')
        curves, data = response.context['curves'], response.context['curve_data']
        self.assertEqual((curves['macro']['count'], len(curves['classes'])), (7, 7))
        self.assertEqual((data['model'], data['name']), ('y_pred_forest', '3'))
        self.assertEqual((data['tp'][-1], data['fp'][-1]), (data['positives'], 506 - data['positives']))
        for value in ('99', 'x', ''):
            response = self.get(self.owner, dataset, **{'class': value})
            self.assertEqual((response.context['curve_data']['model'], response.context['curve_data']['name']),
                             ('y_pred_logreg', '0'))

    def test_class_names_are_escaped(self):
        name = '</script><script>alert(1)</script>'
        content = f'y_true,y_pred,probability:{name},probability:b,probability:<i>\n{name},b,.5,.5,1\nb,b,.5,.5,1\n'
        response = self.get(self.owner, self.make_dataset(content=content.encode()))
        self.assertEqual(response.context['curve_data']['name'], name)
        self.assertNotContains(response, '<script>alert(1)')
        self.assertNotContains(response, 'probability:<i>')

    def test_classes_and_models_without_curves(self):
        content = (b'y_true,y_pred,y_pred_b,probability:a,probability:b,probability:c\n'
                   b'a,c,a,.5,.5,.5\nb,b,a,.5,.5,.5\n')
        dataset = self.make_dataset(content=content)
        response = self.get(self.owner, dataset, **{'class': '2'})  # c is predicted but never actual
        self.assertContains(response, 'no rows of this class')
        self.assertEqual(response.context['curve_data']['name'], 'a')
        response = self.get(self.owner, dataset, model='y_pred_b')
        self.assertContains(response, 'Model y_pred_b is unavailable, because it has no probability column.')
        self.assertContains(response, 'id="curves-heading"')
        self.assertNotContains(response, 'id="curve-data"')
        response = self.get(self.owner, self.make_dataset(content=b'y_true,y_pred,probability:a\na,a,1\n'))
        self.assertContains(response, 'every row has this class')
        self.assertNotContains(response, 'id="curve-data"')

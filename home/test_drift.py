import io
import json
import warnings
from math import log

import numpy as np
from django.test import SimpleTestCase

from neurobazaar.services.analysis.drift import MIN_SHARE, chart, compare, load_columns
from neurobazaar.services.analysis.loader import InvalidResults


def load(text):
    return load_columns(io.BytesIO(text.encode()), 1000, 5, 5000)


def table(values, name='a'):
    """A file with these values in one column. A second column keeps empty values from being blank lines."""
    return load(f'{name},other\n' + ''.join(f'{value},x\n' for value in values))


def drift(reference, current, name='a'):
    """The comparison of one column. Every result must be plain JSON and computed without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = compare(table(reference, name), table(current, name))
    json.dumps(result, allow_nan=False)
    return next(column for column in result['columns'] if column['name'] == name)


def draw(reference, current):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        kind = drift(reference, current)['kind']
        result = chart(table(reference)['columns']['a'], table(current)['columns']['a'], kind)
    json.dumps(result, allow_nan=False)
    return result


class DriftTests(SimpleTestCase):
    def test_identical_files(self):
        data = load('n,c\n1,x\n2,y\n3,x\n4,y\n')
        columns = compare(data, data)['columns']
        self.assertEqual([(c['name'], c['kind'], c['psi'], c['level']) for c in columns],
                         [('n', 'numeric', 0, 'small'), ('c', 'categorical', 0, 'small')])
        self.assertEqual((columns[0]['ks'], columns[0]['p_value']), (0, 1))
        self.assertEqual((columns[1]['ks'], columns[1]['p_value']), (None, None))

    def test_hand_computed_numeric(self):
        # The reference has one value in each of 10 bins. The current file has two in the first five, none in the rest.
        result = drift(range(1, 11), [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        self.assertAlmostEqual(result['psi'], 5 * 0.1 * log(2) + 5 * (MIN_SHARE - 0.1) * log(MIN_SHARE / 0.1))
        self.assertEqual((result['ks'], result['level'], result['reason']), (0.5, 'large', None))
        # Lattice paths that reach a distance of 5: 2 * (C(20, 5) - C(20, 0)) of C(20, 10)
        self.assertAlmostEqual(result['p_value'], 2 * (15504 - 1) / 184756)
        self.assertEqual(result['reference'], {'missing_percent': 0, 'count': 10, 'mean': 5.5, 'median': 5.5})
        self.assertEqual(result['current'], {'missing_percent': 0, 'count': 10, 'mean': 3, 'median': 3})
        self.assertEqual((result['new_values'], result['new_count']), ([], 0))

    def test_hand_computed_categorical(self):
        # Shares 1/2, 1/2 and 3/4, 1/4: 0.25 ln 1.5 + 0.25 ln 2
        result = drift(['x', 'y'] * 2, ['x', 'x', 'x', 'y'])
        self.assertAlmostEqual(result['psi'], 0.25 * log(3))
        self.assertEqual(result['reference'], {'missing_percent': 0, 'count': 4, 'mean': None, 'median': None})

    def test_levels(self):
        # Shares 1/2, 1/2 and q, 1 - q: (q - 0.5) ln(q / (1 - q)) is 0.08, 0.17 and 0.25+
        for ones, level in ((64, 'small'), (70, 'moderate'), (75, 'large')):
            self.assertEqual(drift([0, 1] * 50, [1] * ones + [0] * (100 - ones))['level'], level)

    def test_shift_of_a_constant_reference(self):
        for value in (4, 6):
            result = drift([5] * 10, [value] * 10)
            self.assertAlmostEqual(result['psi'], 2 * (1 - MIN_SHARE) * -log(MIN_SHARE))
            self.assertEqual((result['level'], result['ks']), ('large', 1))
        self.assertEqual(drift([5] * 10, [5] * 3)['psi'], 0)

    def test_shift_of_a_binary_reference(self):
        # Shares 1/2, 1/2 and 9/10, 1/10: 0.4 ln 1.8 + 0.4 ln 5
        result = drift([0, 1] * 5, [0] * 9 + [1])
        self.assertAlmostEqual(result['psi'], 0.4 * log(9))
        self.assertAlmostEqual(result['ks'], 0.4)

    def test_new_categories(self):
        result = drift(['x', 'y'], ['x', 'p', 'q', 'q'])
        self.assertEqual((result['new_values'], result['new_count']), (['q', 'p'], 2))
        result = drift(['x', 'y'], [f'v{i}' for i in range(12)])
        self.assertEqual((len(result['new_values']), result['new_count']), (10, 12))

    def test_too_many_categories(self):
        first, second = [f'v{i}' for i in range(25)], [f'w{i}' for i in range(26)]
        self.assertEqual(drift(first, second[:25])['kind'], 'categorical')
        result = drift(first, second)
        self.assertEqual((result['kind'], result['psi'], result['level']), (None, None, None))
        self.assertIn('51 distinct', result['reason'])

    def test_type_mismatch(self):
        result = drift([1, 2], ['x', 'x'])
        self.assertIsNone(result['kind'])
        self.assertRegex(result['reason'], 'numeric.*categorical')
        self.assertEqual(drift(['true', 'false'], ['x', 'x'])['kind'], 'categorical')

    def test_label_columns_are_categorical(self):
        for name in ('y_true', 'is_ood', 'y_pred', 'y_pred_knn'):
            result = drift([0, 1], [1, 2], name)
            self.assertEqual((result['kind'], result['new_values'], result['ks']), ('categorical', ['2'], None))
        self.assertEqual(drift([0, 1], [1, 2], 'y_predicted')['kind'], 'numeric')
        # Numeric and text classes are compared too, and the notes on numeric statistics do not apply
        result = drift([0, 1], ['cat', 'dog'], 'y_true')
        self.assertEqual((result['kind'], result['notes']), ('categorical', []))
        self.assertEqual(drift([0, 1, 2, 3, 4], [0, 1, 2, 3, 'cat'], 'y_true')['notes'], [])

    def test_columns_of_one_file_and_order(self):
        reference = load('gone,text,same,moved\n1,1,1,1\n1,1,2,1\n')
        current = load('moved,same,text,added\n9,1,x,1\n9,2,x,1\n')
        result = compare(reference, current)
        self.assertEqual([column['name'] for column in result['columns']], ['moved', 'same', 'text'])
        self.assertEqual((result['only_reference'], result['only_current']), (['gone'], ['added']))

    def test_missing_values(self):
        result = drift([1, 2, 3, ''], [1, 'NA', 'null', ' '])
        self.assertEqual((result['reference']['missing_percent'], result['current']['missing_percent']), (25, 75))
        self.assertEqual((result['reference']['count'], result['current']['count']), (3, 1))
        result = drift(['x', 'NA'], ['x', 'x'])
        self.assertEqual((result['psi'], result['reference']['count']), (0, 1))

    def test_nothing_to_compare(self):
        for reference, current, expected in ((['', ''], [1, 2], 'reference'), (['x', 'x'], ['', 'NA'], 'current'),
                                             ([1, 2], ['inf', 'inf'], 'current'), ([''], [''], 'reference')):
            result = drift(reference, current)
            self.assertEqual((result['kind'], result['psi']), (None, None))
            self.assertIn(f'{expected} file', result['reason'])

    def test_notes(self):
        result = drift([1, 2, 3, 4, 'inf'], [1, 2, 3, 4, 'x'])
        self.assertEqual((result['psi'], result['reference']['count']), (0, 4))
        self.assertRegex(result['notes'][1], '^Reference: 1 infinite value')
        self.assertRegex(result['notes'][0], '^Current: 1 row .*not a number')

    def test_extreme_values(self):
        result = drift([-1.7e308, 1.7e308] * 5, [1.7e308] * 9 + [-1.7e308])
        self.assertAlmostEqual(result['psi'], 0.4 * log(9))
        self.assertEqual(drift([1.7e308, 1.6e308], [1, 2])['reference']['mean'], None)
        lowest = -np.finfo(float).max
        self.assertEqual(drift([lowest] * 2, [lowest] * 2)['psi'], 0)
        # Nine extreme values, so the cuts fall between ranks as well
        self.assertEqual(drift([-1.7e308, 0, 1.7e308] * 3, [-1.7e308, 0, 1.7e308] * 3)['psi'], 0)
        self.assertIsNone(draw([-1.7e308, 1.7e308], [0, 1]))

    def test_numeric_chart(self):
        result = draw([0, 1, 2, 3, 'inf'], [2, 60, ''])
        edges = np.array(result['edges'])
        self.assertEqual((len(edges), edges[0], edges[-1]), (31, 0, 60))
        self.assertEqual((sum(result['reference_count']), sum(result['current_count'])), (4, 2))
        for name in ('reference', 'current'):
            self.assertAlmostEqual(float(np.sum(result[f'{name}_density'] * np.diff(edges))), 1)
        self.assertEqual(result['current_count'][1], 1)  # Bins of width 2: the value 2 is in the second
        self.assertIsNotNone(draw([5, 5], [5]))

    def test_categorical_chart(self):
        rows = draw(['x', 'y', 'y', 'z'], ['x', 'p', 'p', 'z', 'z', ''])['rows']
        self.assertEqual([row['value'] for row in rows], ['y', 'z', 'x', 'p'])
        self.assertEqual(rows[1], {'value': 'z', 'reference_count': 1, 'reference_percent': 25,
                                   'current_count': 2, 'current_percent': 40})

    def test_bad_files(self):
        for text, expected in (('', 'empty'), ('a,b\n', 'no data rows'), ('a,b\n1\n', 'number of values'),
                               ('a,a,a (column 1)\n1,2,3\n', r'a \(column 1\)')):
            with self.subTest(text), self.assertRaisesRegex(InvalidResults, expected):
                load(text)

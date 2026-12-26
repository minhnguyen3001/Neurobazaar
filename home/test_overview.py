import io
import json

import numpy as np
from django.conf import settings
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from home.tests import AppTestCase
from neurobazaar.services.analysis.loader import InvalidResults
from neurobazaar.services.analysis.overview import (MAX_CORRELATED, MAX_POINTS, correlate, describe_chart, load_table,
                                                    scatter)

EXAMPLE = settings.BASE_DIR / 'examples' / 'classification_synthetic.csv'


def load(text, max_rows=100, max_columns=5, max_cells=400):
    content = text if isinstance(text, bytes) else text.encode()
    return load_table(io.BytesIO(content), max_rows, max_columns, max_cells)


def column(*values):
    """The only column of a file with these values. A second column keeps empty values from being blank lines."""
    return load('a,b\n' + ''.join(f'{value},x\n' for value in values))['columns'][0]


class OverviewTests(SimpleTestCase):
    def test_hand_computed_numbers(self):
        # Sorted 1 2 3 4 100: quartiles 2 and 4, so the fences are -1 and 7
        result = column(4, 1, 100, 3, 2)
        self.assertEqual((result['type'], result['distinct'], result['missing']), ('numeric', 5, 0))
        stats = result['stats']
        self.assertEqual([stats[k] for k in ('min', 'q1', 'median', 'q3', 'max', 'mean')], [1, 2, 3, 4, 100, 22])
        self.assertAlmostEqual(stats['std'], (7610 / 4) ** 0.5)  # 21² + 20² + 19² + 18² + 78² = 7610
        self.assertEqual((stats['low_fence'], stats['high_fence'], stats['outliers']), (-1, 7, 1))
        # Between two values: 1 2 3 4 gives 1.75, 2.5 and 3.25
        stats = column(1, 2, 3, 4)['stats']
        self.assertEqual([stats[k] for k in ('q1', 'median', 'q3', 'outliers')], [1.75, 2.5, 3.25, 0])

    def test_types(self):
        cases = {
            'numeric': (['1', ' 2 ', '-3e2', '.5'], ['0', '0'], ['inf', '1']),
            'boolean': (['true', 'False', 'TRUE'],),
            'date': (['2024-02-29', '2024-01-01 10:00', '2024-01-01T10:00:00Z'],),
            'categorical': (['a', 'b', 'a', 'b'], ['01/02/2024'] * 2, ['yes', 'yes', 'no', 'no'], ['1_0', '1_0']),
            'text': (['a', 'b', 'c'], ['2024-02-30', '2024-01-01']),
            'empty': (['', 'NA'],),
        }
        for expected, examples in cases.items():
            for values in examples:
                with self.subTest(values=values):
                    self.assertEqual(column(*values)['type'], expected)

    def test_missing_spellings(self):
        result = column('', '  ', 'NA', 'n/a', '#N/A', '<NA>', 'NaN', 'null', 'None', '5')
        self.assertEqual((result['type'], result['missing'], result['missing_percent'], result['distinct']),
                         ('numeric', 9, 90, 1))
        self.assertEqual((result['stats']['mean'], result['stats']['std']), (5, None))
        self.assertEqual(result['notes'], [])

    def test_non_numeric_values_are_reported(self):
        result = column(1, 2, 'unknown', 3, 4, '', '-nan', 5, 6, 7, 8)
        self.assertEqual((result['type'], result['missing'], result['stats']['count']), ('numeric', 1, 8))
        self.assertEqual(len(result['notes']), 1)
        self.assertIn('2 rows (first at line 4)', result['notes'][0])
        self.assertIn('unknown', result['notes'][0])
        # Fewer than 80% numbers: not numeric, and that is reported too
        result = column(1, 2, 3, 'x', 'y')
        self.assertEqual((result['type'], result['stats']), ('text', None))
        self.assertIn('3 of 5', result['notes'][0])

    def test_non_finite_values_are_counted_separately(self):
        result = column(1, 3, 'inf', '-Infinity')
        self.assertEqual((result['non_finite'], result['missing'], result['distinct']), (2, 0, 4))
        self.assertEqual((result['stats']['mean'], result['stats']['max']), (2, 3))
        only = column('inf')
        self.assertEqual((only['type'], only['non_finite'], only['stats']), ('numeric', 1, None))

    def test_constant_column(self):
        stats = column(*[0.1] * 7)['stats']
        self.assertEqual((stats['min'], stats['max'], stats['std'], stats['outliers']), (0.1, 0.1, 0, 0))

    def test_most_frequent_values_and_other(self):
        values = [f'v{i:02}' for i in range(12) for _ in range(12 - i)]  # v00 12 times ... v11 once
        result = column(*values)
        self.assertEqual(result['type'], 'categorical')
        self.assertEqual((len(result['top']), result['top'][0]), (10, {'value': 'v00', 'count': 12}))
        self.assertEqual(result['other'], {'count': 2 + 1, 'distinct': 2})
        self.assertEqual(column('b', 'a', 'b', 'a')['top'], [{'value': 'b', 'count': 2}, {'value': 'a', 'count': 2}])
        self.assertIsNone(column('b', 'b')['other'])

    def test_rows_and_headers(self):
        table = load('\ufeffa,b, a ,\n1,x,1,\n1,x,1,\n\n2,x,1,\n1,x,1,\n')
        self.assertEqual((table['n_rows'], table['duplicate_rows'], table['blank_lines']), (4, 2, 1))
        self.assertEqual([c['name'] for c in table['columns']], ['a (column 1)', 'b', 'a (column 3)', 'unnamed (column 4)'])
        self.assertEqual(table['repeated_names'], ['a'])
        self.assertEqual(table['preview'][0], ('1', 'x', '1', ''))
        self.assertEqual(len(load('a\n' + '1\n' * 30)['preview']), 20)

    def test_problems_are_reported(self):
        cases = {
            'empty': ('', 'empty'),
            'header only': ('a,b\n', 'no data rows'),
            'binary': (b'PK\x03\x04\xff\xfe', 'UTF-8'),
            'unclosed quote': ('a\n"1\n', 'not a valid CSV'),
            'uneven': ('a,b\n1,2\n1\n1,2,3\n', r'2 rows \(first at line 3\).*number of values'),
            'rows': ('a\n' + '1\n' * 101, 'more than 100 rows'),
            'columns': ('a,b,c,d,e,f\n', '6 columns. The limit is 5'),
            'cells': ('a,b,c,d,e\n' + '1,2,3,4,5\n' * 81, 'more than 400 values'),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(InvalidResults, expected):
                load(text)
        self.assertEqual(load('a,b,c,d,e\n' + '1,2,3,4,5\n' * 80)['n_rows'], 80)
        self.assertEqual(load('a\n' + '1\n' * 100)['n_rows'], 100)

    def test_correlation(self):
        # Complete rows for a and b are the first three: deviations (-1, 0, 1) and (-1, 1, 0), so r = 1 / 2
        columns = load('a,b,c,d,e\n1,1,7,-1,x\n2,3,7,-2,x\n3,2,7,-3,x\n4,,7,-4,x\n,9,7,,x\n')['columns']
        result = correlate(columns)
        self.assertEqual((result['names'], result['omitted']), (['a', 'b', 'c', 'd'], []))
        a, b, c, d = (row['cells'] for row in result['rows'])
        self.assertAlmostEqual(a[1]['value'], 0.5)
        self.assertEqual((a[1]['count'], b[0]), (3, a[1]))
        self.assertAlmostEqual(a[3]['value'], -1)
        self.assertEqual((a[3]['count'], a[3]['shade']), (4, 50))
        self.assertEqual([cell['value'] for cell in c], [None] * 4)  # Constant
        self.assertAlmostEqual(d[3]['value'], 1)

    def test_correlation_columns_are_capped(self):
        names = [f'n{i}' for i in range(MAX_CORRELATED + 2)]
        table = load(','.join(names) + '\n' + ','.join('1' * len(names)) + '\n', max_columns=50)
        result = correlate(table['columns'])
        self.assertEqual((result['names'], result['omitted']), (names[:-2], names[-2:]))
        self.assertIsNone(correlate(load('a,b\n1,x\n')['columns']))

    def test_histogram_and_box(self):
        chart = describe_chart(column(1, 2, 3, 4, 100, 'inf'))
        self.assertEqual((sum(chart['count']), chart['edges'][0], chart['edges'][-1]), (5, 1, 100))
        self.assertEqual((chart['whiskers'], chart['outliers'], chart['outliers_omitted']), ([1, 4], [100], 0))

    def test_whiskers_never_end_inside_the_box(self):
        # Quartiles 0.75 and 25.75, high fence 63.25: the largest value inside the fences is below the third quartile
        chart = describe_chart(column(0, 1, 1, 100))
        self.assertEqual(chart['whiskers'], [0, 25.75])

    def test_bars(self):
        chart = describe_chart(column('a', 'b', 'a', 'b', ''))
        self.assertEqual(chart['bars'], [{'value': 'a', 'count': 2}, {'value': 'b', 'count': 2}])
        for values in ([f't{i}' for i in range(11)], ['', ''], ['inf']):  # Nothing repeats, nothing there, nothing finite
            self.assertIsNone(describe_chart(column(*values)))

    def test_scatter_uses_complete_rows(self):
        a, b = load('a,b\n1,2\n,3\n4,inf\n5,6\n')['columns']
        result = scatter(a, b)
        self.assertEqual((result['points'], result['total']), ([[1, 2], [5, 6]], 2))
        self.assertIsNone(scatter(*load('a,b\n1,\n,2\n')['columns']))

    def test_scatter_is_downsampled_deterministically(self):
        text = 'a,b\n' + ''.join(f'{i},{-i}\n' for i in range(5000))
        first, second = (scatter(*load(text, 5000, 5, 10_000)['columns']) for _ in range(2))
        self.assertEqual(first, second)
        self.assertEqual((len(first['points']), first['total']), (MAX_POINTS, 5000))
        self.assertEqual((first['x_range'], first['y_range']), ([0, 4999], [-4999, 0]))  # Of all the points
        self.assertTrue(all(y == -x for x, y in first['points']))
        self.assertEqual(len({x for x, _ in first['points']}), MAX_POINTS)

    def test_extreme_numbers_stay_valid_json(self):
        for values in (['-1.7e308', '1.7e308'], ['1e16', '10000000000000002'], ['0', '5e-324'], ['7', '7'],
                       ['-8e307', '8e307'] * 3):
            with self.subTest(values=values):
                columns = load('a,b\n' + ''.join(f'{v},{v}\n' for v in values))['columns']
                stats = {k: v for k, v in columns[0].items() if k != 'numbers'}
                json.dumps([stats, describe_chart(columns[0]), correlate(columns), scatter(*columns)], allow_nan=False)

    def test_agrees_with_numpy(self):
        values = np.random.default_rng(6).normal(size=(500, 2))
        text = 'a,b\n' + ''.join(f'{a!r},{b!r}\n' for a, b in values.tolist())
        columns = load(text, 500, 5, 1000)['columns']
        self.assertAlmostEqual(columns[0]['stats']['std'], values[:, 0].std(ddof=1))
        self.assertAlmostEqual(correlate(columns)['rows'][0]['cells'][1]['value'], np.corrcoef(values.T)[0, 1])


class OverviewViewTests(AppTestCase):
    def get(self, user, dataset, **params):
        if user:
            self.client.force_login(user)
        return self.client.get(reverse('dataset_overview', args=[dataset.UUID]), params)

    def test_access(self):
        private = self.make_dataset(content=b'a\n1\n')
        public = self.make_dataset('public', content=b'a\n1\n')
        self.assertEqual(self.get(None, private).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.owner, private).status_code, 200)
        self.assertEqual(self.get(self.other, public).status_code, 200)

    def test_example_renders(self):
        response = self.get(self.owner, self.make_dataset(content=EXAMPLE.read_bytes()))
        self.assertContains(response, '400 rows')
        self.assertContains(response, '6 columns')
        self.assertEqual([c['type'] for c in response.context['table']['columns']],
                         ['text', *['categorical'] * 3, *['numeric'] * 2])
        data = response.context['chart_data']
        self.assertEqual(data['column']['name'], 'confidence_model_a')  # The first numeric column
        self.assertEqual((data['scatter']['x'], data['scatter']['y']), ('confidence_model_a', 'confidence_model_b'))

    def test_selected_columns(self):
        dataset = self.make_dataset(content=b'a,b,c,d\n1,2,x,3\n4,5,x,7\n')
        response = self.get(self.owner, dataset, column='2', x='3', y='0')
        data = response.context['chart_data']
        self.assertEqual((data['column']['name'], data['column']['bars']), ('c', [{'value': 'x', 'count': 2}]))
        self.assertEqual((data['scatter']['x'], data['scatter']['y'], data['scatter']['points']), ('d', 'a', [[3, 1], [7, 4]]))
        # Unknown columns, and a scatter column that is not numeric, fall back to the defaults
        data = self.get(self.owner, dataset, column='9', x='2', y='-1').context['chart_data']
        self.assertEqual((data['column']['name'], data['scatter']['x'], data['scatter']['y']), ('a', 'a', 'b'))

    def test_file_without_numbers(self):
        response = self.get(self.owner, self.make_dataset(content=b'a,b\nx,\ny,NA\n'))
        self.assertContains(response, 'There are no numeric columns')
        self.assertContains(response, 'needs at least two numeric columns')
        self.assertContains(response, 'empty')

    def test_names_and_values_are_escaped(self):
        bad = '</script><script>alert(1)</script>'
        content = f'{bad},n,{bad},m\n{bad},1,z,2\n{bad},2,z,oops{bad}\n' + 'q,3,z,4\n' * 9
        dataset = self.make_dataset(content=content.encode())
        for params in ({}, {'column': '0'}, {'column': bad, 'x': bad}):
            response = self.get(self.owner, dataset, **params)
            self.assertContains(response, '&lt;script&gt;alert(1)')
            self.assertNotContains(response, '<script>alert(1)')

    def test_problems_are_shown(self):
        response = self.get(self.owner, self.make_dataset(content=b'a,b\n1\n'))
        self.assertContains(response, 'number of values')
        self.assertNotContains(response, 'id="overview-data"')

    def test_limit_settings(self):
        dataset = self.make_dataset(content=b'a,b\n1,2\n3,4\n')
        for name, expected in (('ROWS', 'more than 1 rows'), ('COLUMNS', 'limit is 1'), ('CELLS', 'more than 1 values')):
            with self.subTest(name), override_settings(**{f'ANALYSIS_MAX_{name}': 1}):
                self.assertContains(self.get(self.owner, dataset), expected)

    def test_explore_button_only_for_csv(self):
        table = self.make_dataset('public', name='Table.CSV')
        other = self.make_dataset('public', name='table.zip')
        self.client.force_login(self.other)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, reverse('dataset_overview', args=[table.UUID]))
        self.assertNotContains(response, reverse('dataset_overview', args=[other.UUID]))

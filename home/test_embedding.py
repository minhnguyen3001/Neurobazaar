import base64
import io
import json

import numpy as np
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from examples.make_real_examples import wine
from home.test_examples import digits_csv, digits_table
from home.tests import AppTestCase
from neurobazaar.services.analysis.embedding import (MAX_TSNE_POINTS, color_options, default_color, describe_colors,
                                                     load_features, project)
from neurobazaar.services.analysis.loader import InvalidResults
from neurobazaar.services.analysis.overview import MAX_POINTS


def load(text, max_rows=10**5, max_columns=2100, max_cells=5 * 10**6):
    content = text if isinstance(text, bytes) else text.encode()
    return load_features(io.BytesIO(content), max_rows, max_columns, max_cells)


def colors(table, key=None):
    return describe_colors(table, key or default_color(table), np.arange(len(table['rows'])))


def grid(n, extra=''):
    """n rows with two features that are different in every row."""
    return f'emb_0,emb_1{extra and ",tag"}\n' + ''.join(f'{i},{i * i % 97}{extra}\n' for i in range(n))


class FeatureTests(SimpleTestCase):
    def test_embedding_columns_win(self):
        table = load('a,emb_0,emb_1,embedding\n1,2,3,4\n')
        self.assertEqual((table['feature_names'], table['embedded'], table['same_scale']), (['emb_0', 'emb_1'], True, True))

    def test_other_numeric_columns(self):
        names = ['sample_id', 'ID', 'is_ood', 'y_true', 'y_pred', 'y_pred_a', 'confidence', 'confidence_a', 'ood_score',
                 'ood_score_a', 'probability:1', 'probability_a:x y', 'width', 'text', 'height']
        table = load(','.join(names) + '\n' + '1,1,0,1,1,1,1,1,1,1,1,1,5,x,6\n' * 2)
        self.assertEqual((table['feature_names'], table['embedded'], table['same_scale']), (['width', 'height'], False, False))
        self.assertTrue(load('pixel_0,pixel_1\n1,2\n')['same_scale'])

    def test_problems_are_reported(self):
        cases = {
            'no features': ('sample_id,name\n1,x\n', 'no feature columns'),
            'not a number': ('emb_0,emb_1\n1,2\n1,x\n', r'Column emb_1: 1 row \(first at line 3\).*not a number'),
            'uneven': ('a,b\n1\n', 'number of values'),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(InvalidResults, expected):
                load(text)
        with self.assertRaisesRegex(InvalidResults, '3 columns. The limit is 2'):
            load('a,b,c\n1,2,3\n', max_columns=2)

    def test_rows_left_out_keep_the_others_exact(self):
        table = load('sample_id,emb_0,emb_1\na,0,0\nb,,1\n\nc,1,0\nd,inf,2\ne,5,5\nf,2,NA\n')
        self.assertEqual(table['complete'].tolist(), [0, 2, 4])
        self.assertEqual(table['incomplete'], [{'name': 'emb_0', 'count': 2}, {'name': 'emb_1', 'count': 1}])
        data = project(table, 'pca', False)['data']
        self.assertEqual((data['lines'], data['ids']), ([2, 5, 7], ['a', 'c', 'e']))
        self.assertEqual(data['rows'], [['a', '0', '0'], ['c', '1', '0'], ['e', '5', '5']])
        self.assertEqual(data['neighbors'], [[1, 2], [0, 2], [1, 0]])
        self.assertAlmostEqual(data['distances'][2][0], 41 ** 0.5)


class ProjectionTests(SimpleTestCase):
    def test_hand_computed_pca(self):
        # A rectangle of 4 by 2: variances 4 : 1 along the axes, whatever the constant column holds
        table = load('emb_0,emb_1,emb_2\n0,0,7\n4,0,7\n0,2,7\n4,2,7\n')
        plot = project(table, 'pca', False)
        np.testing.assert_allclose(plot['data']['variance'], [0.8, 0.2])
        np.testing.assert_allclose(np.abs(plot['data']['points']), [[2, 1]] * 4)
        self.assertEqual((plot['constant'], plot['n_used']), (['emb_2'], 2))
        plot = project(table, 'pca', True)  # Equal variances
        np.testing.assert_allclose(plot['data']['variance'], [0.5, 0.5])
        np.testing.assert_allclose(np.linalg.norm(plot['data']['points'], axis=1), [2 ** 0.5] * 4)

    def test_tsne_is_reproducible(self):
        table = load(wine().to_csv(index=False))
        first, second = (project(table, 'tsne', True)['data']['points'] for _ in range(2))
        self.assertEqual(np.shape(first), (178, 2))
        self.assertEqual(first, second)
        self.assertNotEqual(first, project(table, 'tsne', True, '5')['data']['points'])

    def test_sampled_rows_keep_their_line(self):
        table = load(grid(3000))
        for method, limit in (('pca', MAX_POINTS), ('tsne', MAX_TSNE_POINTS)):
            plot = project(table, method, False)
            data = plot['data']
            self.assertEqual((len(data['points']), len(set(data['lines']))), (limit, limit))
            self.assertTrue(all(int(row[0]) == line - 2 == kept
                                for row, line, kept in zip(data['rows'], data['lines'], plot['kept'])))

    def test_neighbors_agree_with_brute_force(self):
        values = wine().drop(columns='cultivar').to_numpy()
        table = load(wine().to_csv(index=False))
        for standardize in (False, True):
            used = (values - values.mean(axis=0)) / values.std(axis=0) if standardize else values
            distances = np.linalg.norm(used[:, None] - used[None], axis=2)
            np.fill_diagonal(distances, np.inf)
            data = project(table, 'pca', standardize)['data']
            np.testing.assert_allclose(data['distances'], np.sort(distances, axis=1)[:, :5])
            np.testing.assert_allclose(np.take_along_axis(distances, np.array(data['neighbors']), axis=1), data['distances'])

    def test_perplexity(self):
        table = load(grid(31))
        for text, expected in (('', 10), (' ', 10), ('2', 2), ('9.5', 9.5), ('10', 10)):
            self.assertEqual(project(table, 'tsne', False, text)['perplexity'], expected)
        for text in ('1', '10.1', '-5', 'nan', 'inf', 'x'):
            with self.subTest(text), self.assertRaisesRegex(InvalidResults, 'from 2 to 10 for 31 points'):
                project(table, 'tsne', False, text)
        with self.assertRaisesRegex(InvalidResults, 'at least 7 complete rows'):
            project(load(grid(6)), 'tsne', False)
        self.assertIsNone(project(load(grid(6)), 'pca', False, 'x')['perplexity'])

    def test_impossible_projections_are_reported(self):
        cases = {
            'few rows': ('emb_0,emb_1\n1,2\n3,4\n,5\n', 'Only 2 of 3 rows'),
            'constant': ('emb_0,emb_1\n1,2\n1,4\n1,5\n', 'not constant'),
            'extreme': ('emb_0,emb_1\n-1.7e308,2\n1.7e308,4\n1.7e308,5\n', 'too extreme'),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(InvalidResults, expected):
                project(load(text), 'pca', False)

    def test_unusual_numbers_stay_valid_json(self):
        for row in ('1e200', '1e-200', '5e-324', '1e16'):
            for method in ('pca', 'tsne'):
                with self.subTest(row=row, method=method):
                    table = load('emb_0,emb_1\n' + f'0,0\n{row},0\n0,{row}\n' * 4)
                    json.dumps([project(table, method, scale)['data'] for scale in (False, True)], allow_nan=False)

    def test_wide_files_hide_features_first(self):
        n, wide = 1000, 200
        header = [f'emb_{i}' for i in range(wide)] + ['tag']
        text = ','.join(header) + '\n' + ''.join(','.join([str(i)] * wide + ['x']) + '\n' for i in range(n))
        text = text.replace('\n1,1,', '\n1,2,', 1)
        plot = project(load(text), 'pca', False)
        self.assertEqual((plot['hidden_columns'], plot['data']['columns'][-1]), (51, 'tag'))
        self.assertEqual(len(plot['data']['rows'][0]), 150)

    def test_images(self):
        # Pixel columns in another order than their numbers
        header, rows = 'pixel_1,pixel_0,pixel_2,pixel_3\n', '10,0,0,0\n0,10,0,0\n0,0,10,5\n'
        images = project(load(header + rows), 'pca', False)['data']['images']
        self.assertEqual((images['side'], images['low'], images['high']), (2, 0, 10))
        self.assertEqual([list(base64.b64decode(shades)) for shades in images['shades']],
                         [[0, 255, 0, 0], [255, 0, 0, 0], [0, 0, 255, 128]])
        for other in ('pixel_0,pixel_1,pixel_2,pixel_4\n', 'pixel_0,pixel_1,pixel_2,other\n'):
            self.assertIsNone(project(load(other + rows), 'pca', False)['data']['images'])


class ColorTests(SimpleTestCase):
    def test_default(self):
        for header, expected in (('y_true,is_ood,kind,emb_0', '1'), ('y_true,b,kind,emb_0', '0'), ('a,b,kind,emb_0', '2')):
            self.assertEqual(default_color(load(f'{header}\n1,0,x,2\n1,0,x,2\n')), expected)
        self.assertEqual(default_color(load('a,emb_0\n1,2\n')), '1')

    def test_numbers(self):
        result = colors(load('emb_0,n\n1,3\n1,5\n1,inf\n1,\n1,4\n1,7\n1,8\n'), '1')
        self.assertEqual((result['values'], result['range']), ([3, 5, None, None, 4, 7, 8], [3, 8]))

    def test_labels_are_categories(self):
        result = colors(load('emb_0,y_true\n1,10\n1,9\n1,\n1,10\n'))
        self.assertEqual(result['categories'], [{'label': '9', 'count': 1}, {'label': '10', 'count': 2}])
        self.assertEqual((result['codes'], result['missing'], result['other']['count']), ([1, 0, None, 1], 1, 0))
        result = colors(load('emb_0,is_ood\n1,1\n1,0\n'))
        self.assertEqual(([c['label'] for c in result['categories']], result['codes']), (['ID', 'OOD'], [1, 0]))

    def test_many_values_are_grouped(self):
        text = 'emb_0,tag\n' + ''.join(f'1,v{i:02}\n' * (20 - i) for i in range(12))
        result = colors(load(text), '1')
        self.assertEqual([c['label'] for c in result['categories']], [f'v{i:02}' for i in range(10)])
        self.assertEqual(result['other'], {'count': 10 + 9, 'distinct': 2})
        self.assertEqual(set(result['codes'][-19:]), {10})

    def test_correct_or_wrong(self):
        table = load('emb_0,y_true,y_pred_a,is_ood\n1,x,x,0\n1,x,y,0\n1,x,x,1\n1,,x,0\n1,,,1\n1,x,x,?\n')
        self.assertEqual(color_options(table)['correct-2'], 'Correct vs wrong: y_pred_a')
        result = colors(table, 'correct-2')
        self.assertEqual([c['label'] for c in result['categories']], ['correct', 'wrong', 'OOD'])
        self.assertEqual(result['codes'], [0, 1, 2, None, 2, None])
        self.assertNotIn('correct-1', color_options(load('emb_0,y_pred\n1,x\n')))


class EmbeddingViewTests(AppTestCase):
    def get(self, user, dataset, **params):
        if user:
            self.client.force_login(user)
        return self.client.get(reverse('dataset_embedding', args=[dataset.UUID]), params)

    def test_access(self):
        private = self.make_dataset(content=grid(9).encode())
        public = self.make_dataset('public', content=grid(9).encode())
        self.assertEqual(self.get(None, private).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.owner, private).status_code, 200)
        self.assertEqual(self.get(self.other, public).status_code, 200)

    def test_digits_example(self):
        dataset = self.make_dataset(content=digits_csv())
        response = self.get(self.owner, dataset)
        self.assertContains(response, '64 feature columns')
        self.assertContains(response, '1039 of 1039 rows')
        self.assertContains(response, 'Two dimensions cannot keep all the distances')
        self.assertNotContains(response, 'have no meaning')
        data = response.context['plot']['data']
        self.assertEqual([(c['label'], c['count']) for c in data['color']['categories']], [('ID', 506), ('OOD', 533)])
        self.assertFalse(response.context['standardize'])
        table = digits_table()
        self.assertEqual(data['ids'], table['sample_id'].tolist())
        self.assertEqual(data['lines'], list(range(2, 1041)))
        # Undoing the image encoding gives the pixels of the dataset
        shades = np.array([list(base64.b64decode(image)) for image in data['images']['shades']])
        np.testing.assert_array_equal(np.round(shades / 255 * 16), table.filter(like='pixel_'))

        columns = list(table)
        correct = self.get(self.owner, dataset, color=f'correct-{columns.index("y_pred_logreg")}').context['plot']['data']['color']
        counts = {c['label']: c['count'] for c in correct['categories']}
        known = table[table['is_ood'] == 0]
        self.assertEqual(counts, {'OOD': 533, 'correct': (known['y_true'] == known['y_pred_logreg']).sum(),
                                  'wrong': (known['y_true'] != known['y_pred_logreg']).sum()})

        response = self.get(self.owner, dataset, method='tsne', color=str(columns.index('y_true')))
        self.assertContains(response, 'have no meaning')
        self.assertEqual(len(response.context['plot']['data']['color']['categories']), 10)

    def test_parameters(self):
        dataset = self.make_dataset(content=wine().to_csv(index=False).encode())
        response = self.get(self.owner, dataset, method='x', scale='x', color='99')
        self.assertEqual([response.context[k] for k in ('method', 'standardize', 'color')], ['pca', True, '13'])
        self.assertFalse(self.get(self.owner, dataset, scale='none').context['standardize'])
        response = self.get(self.owner, dataset, method='tsne', perplexity='60')
        self.assertContains(response, 'from 2 to 59 for 178 points')
        self.assertContains(response, 'value="60"')  # The form stays, to correct it
        self.assertNotContains(response, 'id="embedding-data"')

    def test_notes(self):
        content = 'emb_0,emb_1,emb_2\n' + '1,2,5\n2,2,5\n3,4,5\n,4,5\n'
        response = self.get(self.owner, self.make_dataset(content=content.encode()))
        self.assertContains(response, '3 of 4 rows')
        self.assertContains(response, 'emb_0 (1)')
        self.assertContains(response, '1 constant feature column in')
        response = self.get(self.owner, self.make_dataset(content=grid(2100).encode()))
        self.assertContains(response, '2000 of the')

    def test_names_and_values_are_escaped(self):
        bad = '</script><script>alert(1)</script>'
        content = f'{bad},emb_{bad},emb_1,sample_id\n' + ''.join(f'{bad},{i},{i * i},{bad}\n' for i in range(9)) + f'x,,1,{bad}\n'
        dataset = self.make_dataset(content=content.encode())
        for params in ({}, {'color': '0'}, {'color': bad, 'perplexity': bad, 'method': 'tsne'}):
            response = self.get(self.owner, dataset, **params)
            self.assertContains(response, '&lt;script&gt;alert(1)')
            self.assertNotContains(response, '<script>alert(1)')

    def test_limits_and_problems_are_shown(self):
        dataset = self.make_dataset(content=b'emb_0,emb_1\n1,2\n3,x\n')
        self.assertContains(self.get(self.owner, dataset), 'Column emb_1')
        with override_settings(ANALYSIS_MAX_FEATURES=1):
            self.assertContains(self.get(self.owner, dataset), 'limit is 1')

    def test_button_only_for_csv(self):
        table = self.make_dataset('public', name='Table.CSV')
        other = self.make_dataset('public', name='table.zip')
        self.client.force_login(self.other)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, reverse('dataset_embedding', args=[table.UUID]))
        self.assertNotContains(response, reverse('dataset_embedding', args=[other.UUID]))

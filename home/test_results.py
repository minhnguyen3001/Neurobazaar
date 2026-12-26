import csv
import io
from uuid import uuid4

from django.test import SimpleTestCase
from django.urls import reverse

from home.test_examples import classification_only_csv, digits_csv, digits_table
from home.tests import AppTestCase
from neurobazaar.services.analysis.loader import load_results
from neurobazaar.services.analysis.results import compare_samples, index_samples

OOD = b'sample_id,is_ood,ood_score\na,0,1\nb,1,2\n'
CLASSES = b'sample_id,y_true,y_pred\na,x,x\nb,y,x\n'


def judge(first, other, id_only=False):
    """The status of the second file, and its reasons as one text. Rows are 'sample_id,is_ood,y_true' texts."""
    def index(rows, header='sample_id,is_ood,y_true'):
        text = '\n'.join([f'{header},ood_score,y_pred', *(f'{row},1,x' for row in rows)])
        return index_samples(load_results(io.BytesIO(text.encode()), 100, 3, 9, 100)['samples'], id_only)
    result = compare_samples(index(*first), index(*other))
    return result['status'], ' '.join(result['reasons'])


class SameSamplesTests(SimpleTestCase):
    ROWS = ['a,0,x', 'b,0,y', 'c,1,']

    def test_same_in_any_order(self):
        self.assertEqual(judge([self.ROWS], [self.ROWS]), ('same samples', ''))
        self.assertEqual(judge([self.ROWS], [['c,ood,', ' b ,id, y', 'a,false,x']]), ('same samples', ''))

    def test_different(self):
        cases = {
            'ids': (['a,0,x', 'c,1,', 'd,0,y', 'e,0,y'], ['1 sample ', 'not in this file', '2 samples ', 'not in the first']),
            'is_ood': (['a,0,x', 'b,1,y', 'c,0,'], ['2 samples ', 'is_ood']),
            'y_true': (['a,0,x', 'b,0,z', 'c,1,'], ['1 sample ', 'y_true']),
        }
        for name, (rows, expected) in cases.items():
            with self.subTest(name):
                status, reasons = judge([self.ROWS], [rows])
                self.assertEqual(status, 'different samples')
                for text in expected:
                    self.assertIn(text, reasons)

    def test_classification_looks_at_id_rows_only(self):
        other = ['a,0,x', 'b,0,y', 'd,1,', 'd,1,', ',1,']
        self.assertEqual(judge([self.ROWS], [other], id_only=True)[0], 'same samples')
        self.assertEqual(judge([self.ROWS], [['a,0,x', 'b,1,y', 'c,1,']], id_only=True)[0], 'different samples')
        # A file without is_ood holds only ID rows
        self.assertEqual(judge([self.ROWS], [['a,x', 'b,y'], 'sample_id,y_true'], id_only=True)[0], 'same samples')

    def test_cannot_tell(self):
        cases = {
            'no column': ((['0,x', '1,'], 'is_ood,y_true'), 'no sample_id column'),
            'two columns': ((['a,a,0,x', 'b,b,1,'], 'sample_id,sample_id,is_ood,y_true'), 'more than one sample_id column'),
            'empty': ((['a,0,x', ' ,0,y', 'c,1,'],), '1 row without a sample_id'),
            'repeated': ((['a,0,x', 'a,0,x', 'a,0,x', 'c,1,'],), '2 rows that repeat'),
        }
        for name, (other, expected) in cases.items():
            with self.subTest(name):
                status, reasons = judge([self.ROWS], other)
                self.assertEqual(status, 'cannot tell')
                self.assertRegex(reasons, f'^This file has .*{expected}')
                status, reasons = judge(other, [self.ROWS])
                self.assertEqual(status, 'cannot tell')
                self.assertRegex(reasons, f'^The first file has .*{expected}')


class ResultsViewTests(AppTestCase):
    def get(self, user, first, *others, **params):
        if user:
            self.client.force_login(user)
        return self.client.get(reverse('dataset_results', args=[first.UUID]),
                               {'with': [getattr(other, 'UUID', other) for other in others], **params})

    def test_access(self):
        private, public = self.make_dataset(content=OOD), self.make_dataset('public', content=OOD)
        self.assertEqual(self.get(None, public, public).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.other, private, public).status_code, 404)
        self.assertEqual(self.get(self.other, public, public, private).status_code, 404)
        self.assertEqual(self.get(self.owner, public, private).status_code, 200)
        for bad in ('nope', '', uuid4()):
            self.assertEqual(self.get(self.owner, public, bad).status_code, 404)

    def test_picker_lists_only_other_visible_csv_files(self):
        first, public = self.make_dataset('public'), self.make_dataset('public', name='Public.CSV')
        self.make_dataset(name='private.csv')
        self.make_dataset('public', name='table.zip')
        self.assertEqual(list(self.get(self.other, first).context['others']), [public])

    def test_at_most_four_more_files(self):
        first, *others = [self.make_dataset(name=f'f{i}.csv', content=OOD) for i in range(6)]
        response = self.get(self.owner, first, *others)
        self.assertContains(response, 'at most 4 more files')
        self.assertNotIn('tables', response.context)
        self.assertContains(response, ' checked', count=5)  # The choice is kept, to be reduced
        # Repeats and the first file itself do not count
        response = self.get(self.owner, first, *others[:4], others[0], first)
        self.assertEqual(len(response.context['tables']['ood']['rows']), 5)

    def test_link_on_analyze_page(self):
        dataset = self.make_dataset(content=OOD)
        self.client.force_login(self.owner)
        self.assertContains(self.client.get(reverse('dataset_analysis', args=[dataset.UUID])),
                            f'href="{reverse("dataset_results", args=[dataset.UUID])}"')

    def test_numbers_equal_the_analyze_page(self):
        table = digits_table()
        first = self.make_dataset(name='all.csv', content=digits_csv())
        other = self.make_dataset(name='part.csv', content=table.drop(columns='confidence_forest')
                                  .iloc[::2].to_csv(index=False).encode())
        response = self.get(self.owner, first, other, invert='ood_score_msp')
        rows = response.context['tables']['ood']['rows'], response.context['tables']['classification']['rows']
        self.assertEqual([len(group) for group in rows], [6, 4])
        self.assertEqual([row['auroc'] for row in rows[0]], sorted((row['auroc'] for row in rows[0]), reverse=True))
        self.assertEqual([row['accuracy'] for row in rows[1]],
                         sorted((row['accuracy'] for row in rows[1]), reverse=True))
        for dataset, name in ((first, '1. all.csv'), (other, '2. part.csv')):
            page = self.client.get(reverse('dataset_analysis', args=[dataset.UUID]), {'invert': 'ood_score_msp'}).context
            ood = {row['name']: row for row in rows[0] if row['file'] == name}
            for method in page['methods']:
                for key in ('auroc', 'aupr_out', 'fpr95', 'n_id', 'n_ood', 'inverted'):
                    self.assertEqual(ood[method['name']][key], method[key])
            models = {row['name']: row for row in rows[1] if row['file'] == name}
            for model in page['models']:
                for key in ('accuracy', 'balanced_accuracy', 'macro_f1'):
                    self.assertEqual(models[model['name']][key], model[key])
                self.assertEqual(models[model['name']]['n_samples'], page['classification']['n_samples'])
            ece = {row['name']: row['ece'] for row in page['confidence_models']}
            self.assertEqual({name: row['ece'] for name, row in models.items()},
                             {name: ece.get(name) for name in models})
        self.assertContains(response, 'n/a')

    def test_ties_keep_the_order_of_the_files(self):
        first, *others = [self.make_dataset(name=f'{name}.csv', content=OOD) for name in 'cab']
        rows = self.get(self.owner, first, *others).context['tables']['ood']['rows']
        self.assertEqual([row['file'] for row in rows], ['1. c.csv', '2. a.csv', '3. b.csv'])

    def test_warning_only_when_samples_differ(self):
        warning = 'differences between the models with differences between the data'
        first = self.make_dataset(content=OOD)
        same = self.make_dataset(name='same.csv', content=OOD)
        response = self.get(self.owner, first, same)
        self.assertContains(response, 'same samples')
        self.assertNotContains(response, warning)
        self.assertNotContains(self.get(self.owner, first), warning)
        for content in (OOD.replace(b'b,', b'c,'), OOD.replace(b'sample_id', b'other')):
            self.assertContains(self.get(self.owner, first, same, self.make_dataset(content=content)), warning, count=1)

    def test_each_analysis_is_judged_by_its_own_rows(self):
        first = self.make_dataset(content=digits_csv())
        other = self.make_dataset(name='id.csv', content=classification_only_csv())
        tables = self.get(self.owner, first, other).context['tables']
        self.assertEqual([file['status'] for file in tables['classification']['samples']], ['same samples'])
        self.assertEqual(tables['ood']['samples'], [])
        self.assertEqual([file['name'] for file in tables['ood']['left_out']], ['2. id.csv'])

    def test_bad_file_is_named_and_the_others_still_show(self):
        first = self.make_dataset(name='first.csv', content=OOD)
        bad = [self.make_dataset(name='binary.csv', content=b'\xff\xfe\x00'),
               self.make_dataset(name='nothing.csv', content=b'a\n1\n')]
        good = self.make_dataset(name='good.csv', content=CLASSES)
        response = self.get(self.owner, first, *bad, good)
        self.assertEqual([file['name'] for file in response.context['failed']], ['2. binary.csv', '3. nothing.csv'])
        self.assertContains(response, 'UTF-8')
        self.assertContains(response, 'Column is_ood is missing.')
        tables = response.context['tables']
        self.assertEqual([row['file'] for row in tables['ood']['rows']], ['1. first.csv'])
        self.assertEqual([row['file'] for row in tables['classification']['rows']], ['4. good.csv'])
        # Also when the first file is the bad one: the next is the one to compare with
        response = self.get(self.owner, bad[0], first, self.make_dataset(content=OOD))
        self.assertEqual([file['status'] for file in response.context['tables']['ood']['samples']], ['same samples'])
        self.assertEqual(self.get(self.owner, bad[0]).status_code, 200)

    def test_names_are_escaped(self):
        bad = '<script>alert("1")</script>'
        text = io.StringIO()
        csv.writer(text).writerows([['is_ood', f'ood_score_{bad}', 'y_true', f'y_pred_{bad}'],
                                    [0, 1, 'x', 'x'], [1, 2, 'x', 'x']])
        content = text.getvalue().encode()
        files = [self.make_dataset(name=f'{bad}.csv', content=data) for data in (content, content, b'', OOD)]
        response = self.get(self.owner, *files)
        self.assertEqual(len(response.context['tables']['ood']['rows']), 3)
        self.assertNotContains(response, '<script>alert')
        self.assertContains(response, '&lt;script&gt;alert')

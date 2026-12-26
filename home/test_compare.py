from django.urls import reverse

from examples.make_real_examples import wine
from home.tests import AppTestCase


class CompareViewTests(AppTestCase):
    def get(self, user, reference, current=None, **params):
        if user:
            self.client.force_login(user)
        if current is not None:
            params['with'] = getattr(current, 'UUID', current)
        return self.client.get(reverse('dataset_compare', args=[reference.UUID]), params)

    def test_access(self):
        private = self.make_dataset(content=b'a\n1\n')
        public = self.make_dataset('public', content=b'a\n1\n')
        self.assertEqual(self.get(None, public, public).status_code, 302)
        self.assertEqual(self.get(self.other, private).status_code, 404)
        self.assertEqual(self.get(self.other, private, public).status_code, 404)
        self.assertEqual(self.get(self.other, public, private).status_code, 404)
        self.assertEqual(self.get(self.other, public, public).status_code, 200)
        self.assertEqual(self.get(self.owner, public, private).status_code, 200)
        for bad in ('nope', ''):
            self.assertEqual(self.get(self.owner, public, bad).status_code, 404)

    def test_picker_lists_only_other_visible_csv_files(self):
        reference = self.make_dataset('public')
        public = self.make_dataset('public', name='Public.CSV')
        self.make_dataset(name='private.csv')
        self.make_dataset('public', name='table.zip')
        response = self.get(self.other, reference)
        self.assertEqual(list(response.context['others']), [public])
        self.assertContains(response, 'Public.CSV (owner, public, ')
        self.assertNotContains(response, 'private.csv')

    def test_no_other_csv_file(self):
        self.assertContains(self.get(self.owner, self.make_dataset()), 'no other CSV file')

    def test_example_renders_and_column_selection(self):
        table = wine()
        first, second = (self.make_dataset(name=f'{i}.csv', content=half.to_csv(index=False).encode())
                         for i, half in enumerate((table.iloc[:89], table.iloc[89:])))
        response = self.get(self.owner, first, second)
        self.assertContains(response, '89 rows', count=2)
        self.assertContains(response, '1 new: cultivar_3')
        compared = response.context['compared']
        self.assertEqual(len(compared), 14)
        self.assertEqual([c['psi'] for c in compared], sorted((c['psi'] for c in compared), reverse=True))
        self.assertIs(response.context['selected'], compared[0])

        numeric = next(i for i, c in enumerate(compared) if c['name'] == 'alcohol')
        data = self.get(self.owner, first, second, column=numeric).context['chart_data']
        self.assertEqual((data['name'], sum(data['reference_count']), sum(data['current_count'])), ('alcohol', 89, 89))

        categorical = next(i for i, c in enumerate(compared) if c['name'] == 'cultivar')
        response = self.get(self.owner, first, second, column=categorical)
        self.assertEqual({row['value']: (row['reference_count'], row['current_count'])
                          for row in response.context['categories']},
                         {'cultivar_1': (59, 0), 'cultivar_2': (30, 41), 'cultivar_3': (0, 48)})
        self.assertNotContains(response, 'id="compare-data"')

        for bad in ('99', '-1', 'alcohol', ''):
            response = self.get(self.owner, first, second, column=bad)
            self.assertEqual(response.context['selected']['name'], response.context['compared'][0]['name'])

    def test_everything_not_compared_is_listed(self):
        reference = self.make_dataset(content=b'a,b,old\n1,,1\n2,,1\n')
        current = self.make_dataset(content=b'a,b,new\ninf,1,1\n3,2,1\n')
        response = self.get(self.owner, reference, current)
        self.assertContains(response, 'The reference file has no values in this column.')
        self.assertContains(response, 'Only in the reference file: old')
        self.assertContains(response, 'Only in the current file: new')
        self.assertContains(response, 'Current: 1 infinite value left out')
        response = self.get(self.owner, reference, self.make_dataset(content=b'z\n1\n\n'))
        self.assertContains(response, '1 blank line is not counted as rows.')
        self.assertContains(response, 'No column could be compared.')

    def test_range_too_extreme_to_bin(self):
        dataset = self.make_dataset(content=b'a\n-1.7e308\n1.7e308\n')
        response = self.get(self.owner, dataset, dataset)
        self.assertContains(response, 'too extreme to bin')
        self.assertNotContains(response, 'id="compare-data"')

    def test_problems_name_the_file(self):
        good = self.make_dataset(name='good.csv')
        bad = self.make_dataset(name='bad.csv', content=b'a,b\n1\n')
        for reference, current, role in ((good, bad, 'current'), (bad, good, 'reference')):
            response = self.get(self.owner, reference, current)
            self.assertContains(response, f'The {role} file, bad.csv:')
            self.assertContains(response, 'number of values')
            self.assertNotContains(response, 'good.csv:')
            self.assertNotIn('result', response.context)
        response = self.get(self.owner, bad, bad)
        self.assertEqual([file['role'] for file in response.context['problems']], ['reference', 'current'])

    def test_names_and_values_are_escaped(self):
        bad = '</script><script>alert(1)</script>'
        content = f'{bad},c\n' + f'1,{bad}\n2,{bad}\n' * 3
        reference = self.make_dataset(content=content.encode())
        current = self.make_dataset(content=(content + f'3,new{bad}\n').encode())
        compared = self.get(self.owner, reference, current).context['compared']
        for i, column in enumerate(compared):
            response = self.get(self.owner, reference, current, column=i)
            self.assertContains(response, '&lt;script&gt;alert(1)')
            self.assertNotContains(response, '<script>alert(1)')
            if column['kind'] == 'numeric':
                self.assertContains(response, 'id="compare-data"')
                self.assertContains(response, r'\u003Cscript\u003Ealert(1)')

    def test_compare_button_only_for_csv(self):
        table = self.make_dataset('public', name='Table.CSV')
        other = self.make_dataset('public', name='table.zip')
        self.client.force_login(self.other)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, reverse('dataset_compare', args=[table.UUID]))
        self.assertNotContains(response, reverse('dataset_compare', args=[other.UUID]))

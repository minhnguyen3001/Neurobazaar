import io
import re
from unittest import mock

from django.conf import settings
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from gridfs import GridOut
from pymongo import MongoClient

from home.tests import AppTestCase
from home.views import read_dataset
from neurobazaar.services import parsed_files
from neurobazaar.services.analysis.loader import InvalidResults
from neurobazaar.services.analysis.overview import load_table
from neurobazaar.services.datastorage.localfs_datastore import LocalFSDatastore

LIMITS = (settings.ANALYSIS_MAX_ROWS, settings.ANALYSIS_MAX_COLUMNS, settings.ANALYSIS_MAX_CELLS)


@override_settings(PARSED_FILES_MAX_BYTES=10)
class ParsedFilesTests(SimpleTestCase):
    def setUp(self):
        parsed_files.clear()
        self.addCleanup(parsed_files.clear)

    def is_cached(self, key):
        """Asks without adding the key, but does mark it as used."""
        try:
            parsed_files.get_or_parse(key, 1, mock.Mock(side_effect=InvalidResults))
        except InvalidResults:
            return False
        return True

    def add(self, key, size):
        return parsed_files.get_or_parse(key, size, object)

    def test_the_same_object_is_returned(self):
        self.assertIs(self.add('a', 5), self.add('a', 5))

    def test_least_recently_used_is_evicted(self):
        for key in 'ab':
            self.add(key, 5)
        self.add('a', 5)
        self.add('c', 5)
        self.assertEqual([self.is_cached(key) for key in 'abc'], [True, False, True])

    def test_one_large_file_evicts_as_many_as_needed(self):
        for key in 'abc':
            self.add(key, 3)
        self.add('d', 7)
        self.assertEqual([self.is_cached(key) for key in 'abcd'], [False, False, True, True])

    def test_file_over_the_budget_is_not_cached_and_evicts_nothing(self):
        self.add('a', 10)
        self.add('b', 11)
        self.assertEqual([self.is_cached(key) for key in 'ab'], [True, False])

    @override_settings(PARSED_FILES_MAX_BYTES=0)
    def test_zero_disables(self):
        self.add('a', 1)
        self.assertFalse(self.is_cached('a'))

    def test_errors_are_not_cached(self):
        with self.assertRaises(InvalidResults):
            parsed_files.get_or_parse('a', 1, mock.Mock(side_effect=InvalidResults))
        self.assertFalse(self.is_cached('a'))

    def test_the_lock_is_free_while_parsing_and_a_double_parse_counts_once(self):
        def parse():
            self.assertFalse(parsed_files._lock.locked())
            self.add('a', 6)  # Another request that finished the same file first
            return 'second'
        parsed_files.get_or_parse('a', 6, parse)
        self.add('b', 4)
        self.assertEqual([self.is_cached(key) for key in 'ab'], [True, True])


class CachedPagesTests(AppTestCase):
    CONTENT = ('id,is_ood,ood_score,ood_score_b,y_true,y_pred,y_pred_b,confidence,confidence_b,f1,f2,group\n' + ''.join(
        f'{i},{int(i % 4 == 0)},{i % 7 / 7},{i % 5},{i % 3},{i % 2},{i % 3},{i % 10 / 10},{i % 9 / 9},'
        f'{i * i % 11 if i % 13 else "inf"},{i % 6 if i % 17 else ""},{"xyz"[i % 3]}\n' for i in range(60))).encode()

    def setUp(self):
        super().setUp()
        parsed_files.clear()
        self.addCleanup(parsed_files.clear)

    def get(self, view, dataset, **params):
        self.client.force_login(self.owner)
        return self.client.get(reverse(view, args=[dataset.UUID]), params)

    def test_pages_are_the_same_as_without_the_cache(self):
        dataset = self.make_dataset(content=self.CONTENT)
        other = self.make_dataset(content=self.CONTENT.replace(b'x\n', b'w\n').replace(b',5,', b',9,'))
        pages = {
            'dataset_overview': [{}, {'column': 9, 'x': 9, 'y': 10}, {'column': 11}],
            'dataset_analysis': [{}, {'method': 'ood_score_b', 'invert': 'ood_score_b', 'model': 'y_pred_b'}],
            'dataset_compare': [{'with': other.UUID}, {'with': other.UUID, 'column': 3}, {'with': dataset.UUID}],
            'dataset_results': [{}, {'with': other.UUID, 'invert': 'ood_score_b'}],
            'dataset_embedding': [{}, {'scale': 'standard', 'color': 9}, {'method': 'tsne', 'color': 'correct-5'}],
        }

        def render(view, params):
            response = self.get(view, dataset, **params)
            self.assertNotIn('problems', response.context)
            self.assertNotIn('plot_problems', response.context)
            return re.sub(r'name="csrfmiddlewaretoken" value="\w+"', '', response.content.decode())

        for view, queries in pages.items():
            with self.subTest(view):
                with override_settings(PARSED_FILES_MAX_BYTES=0):
                    expected = [render(view, params) for params in queries]
                self.assertEqual(len(set(expected)), len(queries))
                for _ in range(2):  # The second round is answered from the cache only
                    self.assertEqual([render(view, params) for params in queries], expected)
                with mock.patch('csv.reader', side_effect=AssertionError('parsed again')):
                    self.assertEqual([render(view, params) for params in queries], expected)

    def test_access_is_checked_when_the_cache_is_filled(self):
        private, public = self.make_dataset(), self.make_dataset('public')
        for view in ('dataset_overview', 'dataset_analysis', 'dataset_embedding', 'dataset_compare',
                     'dataset_results'):
            self.assertEqual(self.get(view, private, **{'with': public.UUID}).status_code, 200)
        self.client.force_login(self.other)
        for view in ('dataset_overview', 'dataset_analysis', 'dataset_embedding', 'dataset_compare',
                     'dataset_results'):
            url = reverse(view, args=[private.UUID])
            self.assertEqual(self.client.get(url, {'with': public.UUID}).status_code, 404)
        for view in ('dataset_compare', 'dataset_results'):
            url = reverse(view, args=[public.UUID])
            self.assertEqual(self.client.get(url, {'with': private.UUID}).status_code, 404)

    def test_unavailable_file_gives_the_same_error_when_cached(self):
        dataset = self.make_dataset()
        self.assertIsNone(read_dataset(dataset, load_table, *LIMITS)[1])
        with mock.patch('home.views.getDataStoreManager') as manager:
            manager.return_value.getDatastore.return_value = None
            self.assertIn('is not available', read_dataset(dataset, load_table, *LIMITS)[1][0])
        LocalFSDatastore(self.dir).delDataset(str(dataset.UUID))
        self.assertIn('not found', read_dataset(dataset, load_table, *LIMITS)[1][0])

    def test_limits_are_part_of_the_key(self):
        dataset = self.make_dataset(content=b'a\n1\n2\n')
        self.assertIsNone(read_dataset(dataset, load_table, 2, 9, 9)[1])
        self.assertIn('more than 1 rows', read_dataset(dataset, load_table, 1, 9, 9)[1][0])

    def test_local_and_gridfs_files_are_read_whole_sized_and_closed(self):
        content = b'a,b\n1,2\n3,4\n'

        def gridfs_file():
            collection = MongoClient(connect=False).data.fs  # Never connects: the chunks are replaced below
            return GridOut(collection, file_document={'_id': 1, 'length': len(content), 'chunkSize': 255})

        for make_file in (lambda: io.BytesIO(content), gridfs_file):
            dataset = self.make_dataset()
            files = [make_file(), make_file()]
            with (mock.patch.object(LocalFSDatastore, 'getDataset', side_effect=files),
                  mock.patch(f'{GridOut.__module__}.GridOutChunkIterator') as chunks,
                  mock.patch.object(parsed_files, 'get_or_parse', wraps=parsed_files.get_or_parse) as cache):
                chunks.return_value.next.return_value = {'data': content}
                first, second = (read_dataset(dataset, load_table, *LIMITS)[0] for _ in files)
            self.assertEqual(first['n_rows'], 2)
            self.assertIs(first, second)
            self.assertEqual([call.args[1] for call in cache.call_args_list], [len(content)] * 2)
            self.assertEqual([file.closed for file in files], [True, True])

"""The trame histogram app, without its web server or any rendering."""
import base64
import importlib.util
from functools import partial
from unittest import mock

from django.conf import settings
from django.test import SimpleTestCase


class HistogramAppTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        spec = importlib.util.spec_from_file_location('histogram_server', settings.BASE_DIR / 'trame' / 'server.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Its own server: test discovery also imports the root test_app.py, which uses the default one
        with mock.patch.object(module, 'get_server', partial(module.get_server, 'test_histogram')):
            cls.app = module.HistogramApp()
        cls.app.client_view = mock.Mock()
        cls.state = cls.app.server.state
        cls.state.ready()

    def load(self, content):
        with self.state:
            self.app.load_file(base64.b64encode(content).decode())

    def bars(self):
        return [(self.app.arrX.GetValue(i), self.app.arrY.GetValue(i)) for i in range(self.app.arrX.GetNumberOfTuples())]

    def test_load_and_pick_a_column(self):
        with self.state:
            self.state.bins = 2
        self.load(b'a,b\n0,10\n1,10\n4,30\n')
        self.assertEqual(self.state.column_options, ['a', 'b'])
        self.assertEqual(self.bars(), [(1, 2), (3, 1)])  # Bins 0-2 and 2-4: each bar is centred in its bin

        with self.state:
            self.state.selected_column = 'b'
        self.assertEqual(self.bars(), [(15, 2), (25, 1)])

        with self.state:
            self.state.bins = 1
        self.assertEqual(self.bars(), [(15, 3), (25, 3)])  # One bin from 10 to 30, drawn as two halves
        with self.state:
            self.state.bins = 2

        self.load(b'b\n0\n8\n')  # Same column name as the one shown
        self.assertEqual(self.bars(), [(2, 1), (6, 1)])
        self.assertEqual(self.state.error_message, '')

    def test_bad_files_are_reported_and_leave_the_chart_alone(self):
        self.load(b'good\n1\n2\n')
        before = self.bars()
        for content, message in ((b'', 'CSV'), (b'\x89PNG\xff\x00', 'CSV'), (b'a,b\n', 'no data rows'),
                                 (b'name\nx\ny\n', '"name"'), (b'gap,b\n1,1\n,2\n', '"gap"')):
            with self.subTest(content=content):
                self.load(content)
                self.assertIn(message, self.state.error_message)
                self.assertEqual(self.bars(), before)
        self.load(b'good\n1\n2\n')
        self.assertEqual(self.state.error_message, '')

    def test_file_contents_are_not_shared_state(self):
        self.load(b'only_here\n123\n')
        self.assertNotIn(base64.b64encode(b'only_here\n123\n').decode(), str(self.state.to_dict()))

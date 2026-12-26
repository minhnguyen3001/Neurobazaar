import atexit
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from unittest import mock

from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from home.models import Datasets, Datastores, LocalFSDatastores, MongoDBDatastores
from neurobazaar.services.datastorage import datastore_manager as manager_module
from neurobazaar.services.datastorage.mongodb_datastore import MongoDBDatastore

# Creating the test database runs post_migrate, which creates the default datastore
# directory. Tests are imported before that, so point it away from the repository here.
settings.DATASTORE['default']['PATH'] = tempfile.mkdtemp()
atexit.register(shutil.rmtree, settings.DATASTORE['default']['PATH'], ignore_errors=True)

PASSWORD = 'correct-horse-42'
MONGO_CLASS = 'neurobazaar.services.datastorage.datastore_manager.MongoDBDatastore'
MONGO_FORM = {
    'add_datastore': '', 'database': 'mongodb', 'datastore_name_mongo': 'mongo',
    'username_mongo': 'mongouser', 'password_mongo': 'secret', 'host_mongo': 'db.invalid',
    'port_mongo': '27017', 'database_mongo': 'data',
}


class SettingsTests(SimpleTestCase):
    def load_settings(self, code, **env):
        env = {'PATH': os.environ['PATH'], 'PYTHONDONTWRITEBYTECODE': '1', **env}
        return subprocess.run(
            [sys.executable, '-c', f'from neurobazaar import settings as s; {code}'],
            cwd=settings.BASE_DIR, env=env, capture_output=True, text=True)

    def test_missing_key_without_debug_is_refused(self):
        result = self.load_settings('')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ImproperlyConfigured', result.stderr)
        self.assertIn('DJANGO_SECRET_KEY', result.stderr)

    def test_debug_uses_a_random_key(self):
        code = 'print(s.DEBUG, s.SECRET_KEY)'
        first = self.load_settings(code, DJANGO_DEBUG='1')
        second = self.load_settings(code, DJANGO_DEBUG='1')
        self.assertTrue(first.stdout.startswith('True '), first.stderr)
        self.assertNotEqual(first.stdout, second.stdout)

    def test_environment_values_are_used(self):
        result = self.load_settings(
            'print(s.DEBUG, s.SECRET_KEY, s.ALLOWED_HOSTS, s.MAX_UPLOAD_BYTES, s.PARSED_FILES_MAX_BYTES)',
            DJANGO_SECRET_KEY='from-env', DJANGO_ALLOWED_HOSTS='a.example, b.example',
            NEUROBAZAAR_MAX_UPLOAD_MB='2', NEUROBAZAAR_CACHE_MB='0')
        self.assertEqual(result.stdout.strip(),
                         "False from-env ['a.example', 'b.example'] 2097152 0", result.stderr)


class FreshInstallTests(SimpleTestCase):
    def test_migrate_creates_the_default_datastore_without_debug(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {'PATH': os.environ['PATH'], 'PYTHONDONTWRITEBYTECODE': '1', 'DJANGO_SECRET_KEY': 'test-only',
                   'DJANGO_ALLOWED_HOSTS': 'localhost', 'NEUROBAZAAR_DB_PATH': os.path.join(folder, 'db'),
                   'NEUROBAZAAR_DATASTORE_PATH': os.path.join(folder, 'store')}
            code = 'from home.models import Datastores; print(list(Datastores.objects.values_list("Name", flat=True)))'
            for command in (['migrate', '-v0'], ['shell', '-v0', '-c', code]):
                result = subprocess.run([sys.executable, 'manage.py', *command], cwd=settings.BASE_DIR, env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "['default']")


class AppTestCase(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = User.objects.create_user('owner', password=PASSWORD)
        cls.other = User.objects.create_user('other', password=PASSWORD)
        cls.admin = User.objects.create_superuser('root', password=PASSWORD)

    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        manager_module.datastore_manager = None
        self.addCleanup(setattr, manager_module, 'datastore_manager', None)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.store = LocalFSDatastores.objects.create(
            Name='store', Type='localfs', Connected=True, Directory_Path=self.dir)

    def make_dataset(self, repo='private', name='data.csv', content=b'a,b\n1,2\n'):
        dataset = Datasets.objects.create(
            Username=self.owner, Name=name, Repository=repo, Datastore_UUID=self.store)
        with open(os.path.join(self.dir, str(dataset.UUID)), 'wb') as stored:
            stored.write(content)
        return dataset

    def post(self, user, view='datasets', follow=False, **data):
        if user:
            self.client.force_login(user)
        return self.client.post(reverse(view), data, follow=follow)


class MigrationTests(TestCase):
    def test_migrations_match_models(self):
        call_command('makemigrations', '--check', '--dry-run', stdout=io.StringIO())


class DatastoreViewTests(AppTestCase):
    def test_only_superusers_have_access(self):
        self.assertEqual(self.client.get(reverse('datastore')).status_code, 302)
        target = os.path.join(self.dir, 'new')
        form = {'add_datastore': '', 'database': 'filesystem',
                'datastore_name': 'x', 'destination_path': target}
        self.assertEqual(self.post(None, 'datastore', **form).status_code, 302)
        self.assertEqual(self.post(self.other, 'datastore', **form).status_code, 403)
        self.assertEqual(self.post(self.other, 'datastore', remove_datastore='',
                                   datastore_id=self.store.UUID).status_code, 403)
        self.assertFalse(os.path.exists(target))
        self.assertTrue(Datastores.objects.filter(UUID=self.store.UUID).exists())
        self.assertFalse(Datastores.objects.filter(Name='x').exists())

    def test_add_filesystem_datastore(self):
        target = os.path.join(self.dir, 'new')
        self.post(self.admin, 'datastore', add_datastore='', database='filesystem',
                  datastore_name='x', destination_path=target)
        self.assertEqual(LocalFSDatastores.objects.get(Name='x').Type, 'localfs')
        self.assertTrue(os.path.isdir(target))

    def test_unusable_paths_are_rejected(self):
        blocker = os.path.join(self.dir, 'file')
        open(blocker, 'w').close()
        for path in ('', '   ', blocker):
            with self.subTest(path=path):
                response = self.post(self.admin, 'datastore', add_datastore='',
                                     database='filesystem', datastore_name='x', destination_path=path)
                self.assertContains(response, 'Datastore not added')
                self.assertFalse(Datastores.objects.filter(Name='x').exists())

    def test_unreachable_mongodb_is_not_saved(self):
        with mock.patch(MONGO_CLASS, side_effect=ConnectionError('no route')):
            response = self.post(self.admin, 'datastore', **MONGO_FORM)
        self.assertContains(response, 'no route')
        self.assertFalse(MongoDBDatastores.objects.exists())

    def test_mongodb_with_invalid_port_is_not_saved(self):
        response = self.post(self.admin, 'datastore', **{**MONGO_FORM, 'port_mongo': 'abc'})
        self.assertContains(response, 'Datastore not added')
        self.assertFalse(MongoDBDatastores.objects.exists())

    def test_added_mongodb_is_found_by_the_manager(self):
        with mock.patch(MONGO_CLASS) as mongo:
            self.post(self.admin, 'datastore', **MONGO_FORM)
            record = MongoDBDatastores.objects.get()
            found = manager_module.getDataStoreManager().getDatastore(str(record.UUID))
        self.assertIs(found, mongo.return_value)
        mongo.assert_called_once()

    def test_removed_datastore_stays_removed(self):
        manager = manager_module.getDataStoreManager()
        self.assertIsNotNone(manager.getDatastore(str(self.store.UUID)))
        self.post(self.admin, 'datastore', remove_datastore='', datastore_id=self.store.UUID)
        self.assertFalse(Datastores.objects.filter(UUID=self.store.UUID).exists())
        self.assertIsNone(manager.getDatastore(str(self.store.UUID)))

    def test_referenced_datastore_is_kept_and_usable(self):
        dataset = self.make_dataset()
        response = self.post(self.admin, 'datastore', remove_datastore='', datastore_id=self.store.UUID)
        self.assertContains(response, 'still referenced')
        self.assertTrue(Datastores.objects.filter(UUID=self.store.UUID).exists())
        self.assertEqual(self.post(self.owner, download_file=dataset.UUID).status_code, 200)

    def test_bad_datastore_ids_are_reported(self):
        for action in ('datastore_id', 'connect_datastore', 'disconnect_datastore'):
            for value in ('nope', uuid.uuid4()):
                with self.subTest(action=action, value=value):
                    data = {action: value}
                    if action == 'datastore_id':
                        data['remove_datastore'] = ''
                    self.assertContains(self.post(self.admin, 'datastore', **data), 'Datastore not found')

    def test_mongodb_password_is_masked(self):
        self.client.force_login(self.admin)
        self.assertContains(self.client.get(reverse('datastore')),
                            '<input type="password" class="form-control" id="password_mongo" name="password_mongo">',
                            html=True)


class DatastoreManagerTests(AppTestCase):
    def test_unreachable_mongodb_does_not_break_other_datastores(self):
        broken = MongoDBDatastores.objects.create(
            Name='m', Type='mongodb', Host='h', Port=1, Username='u', Password='p', Database='d')
        with mock.patch(MONGO_CLASS, side_effect=ConnectionError('down')):
            manager = manager_module.getDataStoreManager()
            self.assertIsNotNone(manager.getDatastore(str(self.store.UUID)))
            self.assertIsNone(manager.getDatastore(str(broken.UUID)))

    def test_migrate_does_not_mark_unreachable_datastores_connected(self):
        broken = MongoDBDatastores.objects.create(
            Name='m', Type='mongodb', Host='h', Port=1, Username='u', Password='p', Database='d')
        with mock.patch(MONGO_CLASS, side_effect=ConnectionError('down')):
            call_command('migrate', verbosity=0)
        self.assertTrue(Datastores.objects.get(UUID=self.store.UUID).Connected)
        self.assertFalse(Datastores.objects.get(UUID=broken.UUID).Connected)

    def test_mongodb_credentials_are_encoded(self):
        module = 'neurobazaar.services.datastorage.mongodb_datastore'
        with mock.patch(f'{module}.MongoClient') as client, mock.patch(f'{module}.GridFS'):
            MongoDBDatastore('us@er', 'p:/ss word', 'host', '27017', 'db')
        self.assertEqual(client.call_args.args[0], 'mongodb://us%40er:p%3A%2Fss+word@host:27017/')


class DatasetAccessTests(AppTestCase):
    def test_download(self):
        private, public = self.make_dataset(), self.make_dataset('public')
        response = self.post(self.owner, download_file=private.UUID)
        self.assertEqual(b''.join(response.streaming_content), b'a,b\n1,2\n')
        self.assertEqual(self.post(self.other, download_file=public.UUID).status_code, 200)
        self.assertEqual(self.post(self.other, download_file=private.UUID).status_code, 404)
        self.assertEqual(self.post(self.admin, download_file=private.UUID).status_code, 404)

    def test_download_reports_missing_file_and_unavailable_datastore(self):
        dataset = self.make_dataset(name='gone.csv')
        os.remove(os.path.join(self.dir, str(dataset.UUID)))
        self.assertContains(self.post(self.owner, follow=True, download_file=dataset.UUID),
                            'File gone.csv not found')
        with mock.patch.object(manager_module.DatastoreManager, 'getDatastore', return_value=None):
            self.assertContains(self.post(self.owner, follow=True, download_file=dataset.UUID),
                                'not available')

    def test_delete(self):
        private, public = self.make_dataset(), self.make_dataset('public')
        for dataset in (private, public):
            self.assertEqual(self.post(self.other, delete_file=dataset.UUID).status_code, 404)
        self.assertEqual(Datasets.objects.count(), 2)
        self.post(self.owner, delete_file=private.UUID)
        self.post(self.admin, delete_file=public.UUID)
        self.assertEqual(Datasets.objects.count(), 0)
        self.assertTrue(os.path.exists(os.path.join(self.dir, str(private.UUID))))

    def test_reactions_only_on_visible_datasets(self):
        private, public = self.make_dataset(), self.make_dataset('public')
        for action in ('like_file', 'dislike_file', 'copy_to_favorites'):
            self.assertEqual(self.post(self.other, **{action: private.UUID}).status_code, 404)
            self.assertEqual(self.post(self.other, **{action: public.UUID}).status_code, 302)
        private.refresh_from_db()
        public.refresh_from_db()
        self.assertEqual((private.Likes, private.Dislikes), (0, 0))
        self.assertEqual((public.Likes, public.Dislikes), (0, 1))

    def test_unknown_and_malformed_ids_are_404(self):
        for action in ('download_file', 'delete_file', 'like_file', 'dislike_file',
                       'copy_to_favorites', 'remove_from_favorites'):
            for value in ('nope', '', uuid.uuid4()):
                with self.subTest(action=action, value=value):
                    self.assertEqual(self.post(self.owner, **{action: value}).status_code, 404)


class VoteTests(AppTestCase):
    def test_one_vote_per_user_can_be_switched(self):
        dataset = self.make_dataset('public')
        Datasets.objects.update(Likes=5, Dislikes=3)  # counted before voters were recorded
        for user, action, expected in (
                (self.other, 'like_file', (6, 3)), (self.other, 'like_file', (6, 3)),
                (self.other, 'dislike_file', (5, 4)), (self.other, 'dislike_file', (5, 4)),
                (self.owner, 'dislike_file', (5, 5)), (self.other, 'like_file', (6, 4))):
            with self.subTest(user=user.username, action=action, expected=expected):
                self.assertEqual(self.post(user, **{action: dataset.UUID}).status_code, 302)
                dataset.refresh_from_db()
                self.assertEqual((dataset.Likes, dataset.Dislikes), expected)
        self.assertEqual(list(dataset.LikedBy.all()), [self.other])
        self.assertEqual(list(dataset.DislikedBy.all()), [self.owner])


class LogoutTests(AppTestCase):
    def test_get_keeps_the_session(self):
        self.client.force_login(self.owner)
        self.assertEqual(self.client.get(reverse('logout')).status_code, 405)
        self.assertIn('_auth_user_id', self.client.session)

    def test_page_form_logs_out_with_a_csrf_token(self):
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.owner)
        html = client.get(reverse('datasets')).content.decode()
        form = re.search(r'<form[^>]*action="/logout"[^>]*>.*?</form>', html, re.S).group()
        self.assertIn('method="post"', form)
        token = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', form).group(1)
        response = client.post(reverse('logout'), {'csrfmiddlewaretoken': token})
        self.assertRedirects(response, '/login_register', fetch_redirect_response=False)
        self.assertNotIn('_auth_user_id', client.session)


class FavoriteTests(AppTestCase):
    def test_favorite_and_unfavorite(self):
        dataset = self.make_dataset('public')
        for _ in range(2):
            self.post(self.other, copy_to_favorites=dataset.UUID)
        self.assertEqual(Datasets.objects.count(), 1)
        response = self.client.get(reverse('datasets'))
        self.assertEqual(list(response.context['favorite_datasets']), [dataset])
        self.assertContains(response, 'name="remove_from_favorites"', count=1)
        self.assertEqual(list(self.client.get(reverse('workspaces')).context['datasets']['Favorites']), [dataset])

        self.post(self.other, remove_from_favorites=dataset.UUID)
        self.assertEqual(list(self.client.get(reverse('datasets')).context['favorite_datasets']), [])
        self.assertTrue(Datasets.objects.filter(UUID=dataset.UUID).exists())

    def test_favorite_made_private_is_hidden(self):
        dataset = self.make_dataset('public')
        self.post(self.other, copy_to_favorites=dataset.UUID)
        Datasets.objects.update(Repository='private')
        for view in ('datasets', 'workspaces'):
            self.assertNotContains(self.client.get(reverse(view)), str(dataset.UUID))


class TemplateTests(AppTestCase):
    def test_like_buttons_are_forms(self):
        self.make_dataset('public')
        self.client.force_login(self.owner)
        response = self.client.get(reverse('datasets'))
        self.assertContains(response, 'name="like_file"')
        self.assertContains(response, 'name="dislike_file"')
        self.assertNotContains(response, 'likeFile(')

    def test_dataset_names_stay_out_of_scripts(self):
        self.make_dataset('public', name='${alert(1)}`.csv')
        self.client.force_login(self.other)
        html = self.client.get(reverse('workspaces')).content.decode()
        self.assertIn('${alert(1)}', html)
        for script in html.split('<script')[1:]:
            self.assertNotIn('${alert(1)}', script.split('</script>')[0])

    def test_username_is_escaped_for_javascript(self):
        self.client.force_login(User.objects.create_user('back\\slash', password=PASSWORD))
        self.assertContains(self.client.get(reverse('workspaces')), 'back\\u005Cslash')

    def test_workspaces_renders_without_vite_build(self):
        self.client.force_login(self.owner)
        with override_settings(VITE_READY=False):
            self.assertContains(self.client.get(reverse('workspaces')), 'npm run build')


class UploadTests(AppTestCase):
    def upload(self, **changes):
        data = {'dname': SimpleUploadedFile('up.csv', b'12345'), 'description': 'd',
                'repo': 'private', 'datastore': self.store.UUID, **changes}
        return self.post(self.owner, follow=True, **{k: v for k, v in data.items() if v is not None})

    def test_upload_stores_the_file(self):
        self.assertContains(self.upload(), 'File uploaded')
        dataset = Datasets.objects.get(Name='up.csv')
        with open(os.path.join(self.dir, str(dataset.UUID)), 'rb') as stored:
            self.assertEqual(stored.read(), b'12345')

    @override_settings(MAX_UPLOAD_BYTES=5)
    def test_invalid_uploads_show_a_specific_message(self):
        offline = LocalFSDatastores.objects.create(
            Name='offline', Type='localfs', Connected=False, Directory_Path=self.dir)
        cases = [
            ({'dname': None}, 'Choose a file'),
            ({'dname': SimpleUploadedFile('big.csv', b'123456')}, 'too large'),
            ({'repo': 'favorites'}, 'public or private'),
            ({'repo': None}, 'public or private'),
            ({'datastore': 'nope'}, 'datastore does not exist'),
            ({'datastore': None}, 'datastore does not exist'),
            ({'datastore': uuid.uuid4()}, 'datastore does not exist'),
            ({'datastore': offline.UUID}, 'is not connected'),
        ]
        for changes, message in cases:
            with self.subTest(message=message, changes=changes):
                self.assertContains(self.upload(**changes), message)
        self.assertFalse(Datasets.objects.exists())
        self.assertEqual(os.listdir(self.dir), [])

    def test_storage_failure_is_reported(self):
        shutil.rmtree(self.dir)
        manager_module.getDataStoreManager()
        shutil.rmtree(self.dir)
        self.assertContains(self.upload(), 'could not be stored')
        self.assertFalse(Datasets.objects.exists())


class RegistrationTests(TestCase):
    def register(self, username, password, repeat=None):
        return self.client.post(reverse('login_register'), {
            'register_submit': '', 'username': username, 'password1': password,
            'password2': password if repeat is None else repeat})

    def test_configured_password_validators_apply(self):
        for username, password in (('u', 'password123'), ('margarita', 'margarita1'),
                                   ('u', 'x7k'), ('u', '8301746529')):
            with self.subTest(password=password):
                self.assertEqual(self.register(username, password).status_code, 200)
                self.assertFalse(User.objects.filter(username=username).exists())

    def test_mismatch_and_success(self):
        self.assertContains(self.register('u', PASSWORD, 'different'), 'Passwords do not match')
        self.assertRedirects(self.register('u', PASSWORD), '/login_register')
        self.assertTrue(self.client.login(username='u', password=PASSWORD))

    def test_invalid_username_is_refused(self):
        for username, message in (('', 'This field cannot be blank.'),
                                  ('a' * 151, 'at most 150 characters'),
                                  ('bad name!', 'Enter a valid username')):
            with self.subTest(message=message):
                self.assertContains(self.register(username, PASSWORD), message)
        self.assertFalse(User.objects.exists())

    def test_missing_fields_are_refused(self):
        for data in ({}, {'username': 'u'}, {'password1': PASSWORD, 'password2': PASSWORD}):
            with self.subTest(fields=list(data)):
                response = self.client.post(reverse('login_register'), {'register_submit': '', **data})
                self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.exists())

    def test_existing_accounts_still_log_in(self):
        User.objects.create_user('old name!', password=PASSWORD)  # not revalidated at login
        response = self.client.post(reverse('login_register'), {
            'login_submit': '', 'username': 'old name!', 'password': PASSWORD})
        self.assertRedirects(response, '/', fetch_redirect_response=False)

    def test_look_alike_username_is_the_same_account(self):
        User.objects.create_user('u', password=PASSWORD)
        self.assertContains(self.register('\uff55', PASSWORD), 'Username already exists.')  # Full-width u
        response = self.client.post(reverse('login_register'), {
            'login_submit': '', 'username': '\uff55', 'password': PASSWORD})
        self.assertRedirects(response, '/', fetch_redirect_response=False)

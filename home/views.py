import logging
import os
import time
from django.conf import settings
from django.http import FileResponse, Http404
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.models import User
from django.contrib.auth import logout, authenticate, login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.password_validation import validate_password
from django.views.decorators.http import require_POST
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.db.models import F, Q
from django.db.models.deletion import ProtectedError
from pymongo.errors import PyMongoError
from home.models import Datasets, Datastores, LocalFSDatastores, MongoDBDatastores
from neurobazaar.services import parsed_files
from neurobazaar.services.analysis.calibration import describe_model, summarize_confidence
from neurobazaar.services.analysis.classification import count_matrix, describe_classes, summarize_model
from neurobazaar.services.analysis.curves import curve_points, describe_curves
from neurobazaar.services.analysis.drift import chart as drift_chart, compare, load_columns
from neurobazaar.services.analysis.embedding import (MAX_TSNE_POINTS, color_options, default_color, describe_colors,
                                                     load_features, project)
from neurobazaar.services.analysis.loader import InvalidResults, load_results
from neurobazaar.services.analysis.ood import analyze_method, summarize
from neurobazaar.services.analysis.overview import (MISSING, correlate, describe_chart, load_table, numeric_columns,
                                                    scatter)
from neurobazaar.services.analysis.results import classification_rows, compare_samples, index_samples, ood_rows
from neurobazaar.services.datastorage.datastore_manager import getDataStoreManager

# Create your views here.
def index(request):
    username = None
    if request.user.is_authenticated:
        username = request.user.username
    return render(request, 'index.html', {'username': username})

@require_POST
def logoutUser(request):
    logout(request)
    return redirect('/login_register')

@login_required
def datastore(request):
    if not request.user.is_superuser:
        raise PermissionDenied
    protected_error = False
    # Handle form submissions for adding or removing datastores
    if request.method == 'POST':
        if 'add_datastore' in request.POST:
            database_type = request.POST.get('database')
            manager = getDataStoreManager()
            try:
                if database_type == 'filesystem':
                    record = LocalFSDatastores(
                        Name=request.POST.get('datastore_name', ''),
                        Type='localfs',
                        Connected=True,
                        Directory_Path=request.POST.get('destination_path', '').strip()
                    )
                    record.full_clean()
                    manager.addLocalFSDatastore(record.UUID, record.Directory_Path)
                    record.save()

                elif database_type == 'mongodb':
                    record = MongoDBDatastores(
                        Name=request.POST.get('datastore_name_mongo', ''),
                        Type='mongodb',
                        Connected=True,
                        Host=request.POST.get('host_mongo', ''),
                        Port=request.POST.get('port_mongo', ''),
                        Username=request.POST.get('username_mongo', ''),
                        Password=request.POST.get('password_mongo', ''),
                        Database=request.POST.get('database_mongo', '')
                    )
                    record.full_clean(exclude=['Collection'])  # The form does not ask for a collection
                    manager.addMongoDBDatastore(record.UUID, record.Username, record.Password,
                                                record.Host, record.Port, record.Database)
                    record.save()

            except ValidationError as e:
                for field, errors in e.message_dict.items():
                    messages.error(request, f"Datastore not added. {field.replace('_', ' ')}: {' '.join(errors)}")
            except OSError as e:  # Includes ConnectionError from an unreachable MongoDB
                messages.error(request, f"Datastore not added. {e}")

        elif 'remove_datastore' in request.POST:
            try:
                datastore = Datastores.objects.get(UUID=request.POST.get('datastore_id'))
                datastore_id = str(datastore.UUID)
                # Delete the record first: a protected datastore must stay usable
                datastore.delete()
                getDataStoreManager().removeDataStore(datastore_id)
                messages.success(request, "Datastore removed successfully.")
            except ProtectedError:
                protected_error = True
            except (Datastores.DoesNotExist, ValidationError):
                messages.error(request, "Datastore not found.")

        elif 'connect_datastore' in request.POST:
            datastore_id = request.POST.get('connect_datastore')
            try:
                datastore = Datastores.objects.get(UUID=datastore_id)
                datastore.Connected = True
                datastore.save()
                messages.success(request, f"{datastore.Name} connected successfully.")
            except (Datastores.DoesNotExist, ValidationError):
                messages.error(request, "Datastore not found.")

        elif 'disconnect_datastore' in request.POST:
            datastore_id = request.POST.get('disconnect_datastore')
            try:
                datastore = Datastores.objects.get(UUID=datastore_id)
                datastore.Connected = False
                datastore.save()
                messages.success(request, f"{datastore.Name} disconnected successfully.")
            except (Datastores.DoesNotExist, ValidationError):
                messages.error(request, "Datastore not found.")

    datastores = Datastores.objects.all()
    return render(request, 'datastore.html', {
        'datastores': datastores,
        'username': request.user.username,
        'protected_error': protected_error
    })
    
def login_register(request):
    login_form_visible = True
    register_form_visible = False

    if request.method == 'POST':
        if 'login_submit' in request.POST:
            username = User.normalize_username(request.POST.get('username'))
            password = request.POST.get('password')
            user = authenticate(username=username, password=password)
            if user is not None:
                login(request, user)
                return redirect('/')
            else:
                messages.error(request, 'Invalid username or password.')

        elif 'register_submit' in request.POST:
            username = User.normalize_username(request.POST.get('username', ''))  # As create_user stores it
            password1 = request.POST.get('password1', '')
            password2 = request.POST.get('password2', '')

            if password1 != password2:
                messages.error(request, 'Passwords do not match.')
                register_form_visible = True
                login_form_visible = False

            elif User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists.')
                register_form_visible = True
                login_form_visible = False

            else:
                try:
                    User._meta.get_field('username').clean(username, None)
                    validate_password(password1, user=User(username=username))
                except ValidationError as e:
                    for error in e.messages:
                        messages.error(request, error)
                    register_form_visible = True
                    login_form_visible = False
                else:
                    # Create user if all checks pass
                    User.objects.create_user(username=username, password=password1)
                    messages.success(request, 'Account created successfully. You can now login.')
                    return redirect('/login_register')

    # If GET request or form submission didn't succeed, render the login/register form
    return render(request, 'login_register.html', {'login_form_visible': login_form_visible, 'register_form_visible': register_form_visible})

def visible_datasets(user):
    return Datasets.objects.filter(Q(Repository='public') | Q(Username=user))

def get_dataset_or_404(queryset, dataset_id):
    try:
        return queryset.get(UUID=dataset_id)
    except (Datasets.DoesNotExist, ValidationError):  # ValidationError: malformed UUID
        raise Http404("Dataset not found")

def open_dataset(dataset):
    """Returns (file, None), or (None, the reason it cannot be opened)."""
    datastore = getDataStoreManager().getDatastore(str(dataset.Datastore_UUID_id))
    if datastore is None:
        return None, f"The datastore holding {dataset.Name} is not available."
    try:
        file_obj = datastore.getDataset(str(dataset.UUID))
    except (OSError, PyMongoError):
        logging.exception("Reading a dataset failed")
        return None, f"File {dataset.Name} could not be read."
    if file_obj is None:
        return None, f"File {dataset.Name} not found."
    return file_obj, None

def read_dataset(dataset, load, *limits):
    """Returns (what load makes of the file, None), or (None, the problems to show).

    The result can be shared with other requests, so it must not be changed.
    """
    file_obj, error = open_dataset(dataset)
    if error:
        return None, [error]
    try:
        with file_obj:
            size = file_obj.seek(0, os.SEEK_END)
            file_obj.seek(0)
            # A stored file never changes, so its UUID stands for its contents
            return parsed_files.get_or_parse((dataset.UUID, load, limits), size, lambda: load(file_obj, *limits)), None
    except InvalidResults as e:
        return None, e.args
    except (OSError, PyMongoError):
        logging.exception("Reading a dataset failed")
        return None, [f"File {dataset.Name} could not be read."]

def upload_dataset(request):
    """Stores the posted file, or returns the reason it was refused."""
    start_time = time.time()
    dname = request.FILES.get('dname')
    repo = request.POST.get('repo')
    if dname is None:
        return "Choose a file to upload."
    # shortcut: the body is already spooled to temp disk here, cap it at the web server when deploying publicly
    if dname.size > settings.MAX_UPLOAD_BYTES:
        return f"File is too large. The limit is {settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
    if repo not in ('public', 'private'):
        return "Repository must be public or private."
    try:
        datastore_instance = Datastores.objects.get(UUID=request.POST.get('datastore'))
    except (Datastores.DoesNotExist, ValidationError):
        return "The selected datastore does not exist."
    if not datastore_instance.Connected:
        return f"Datastore {datastore_instance.Name} is not connected."
    datastore = getDataStoreManager().getDatastore(str(datastore_instance.UUID))
    if datastore is None:
        return f"Datastore {datastore_instance.Name} is not available."
    try:
        datasetid = datastore.putDataset(dname)
    except (OSError, PyMongoError):
        logging.exception("Dataset upload failed")
        return f"The file could not be stored in datastore {datastore_instance.Name}."

    Datasets.objects.create(
        Username=request.user,
        Name=dname.name,
        UUID=datasetid,
        Datastore_UUID=datastore_instance,
        Description=request.POST.get('description', ''),
        Repository=repo,
    )
    messages.info(request, f"File uploaded in {time.time() - start_time:.4f} seconds.")

def cast_vote(dataset, user, liked):
    """Records one vote per user and dataset, moving it when the user changes their mind."""
    chosen, other = (Datasets.LikedBy, 'Likes'), (Datasets.DislikedBy, 'Dislikes')
    if not liked:
        chosen, other = other, chosen
    row = {'datasets': dataset, 'user': user}
    target = Datasets.objects.filter(UUID=dataset.UUID)
    with transaction.atomic():
        # Writing first locks the dataset, so a like and a dislike sent together cannot both be recorded.
        target.update(Likes=F('Likes'))
        _, created = chosen[0].through.objects.get_or_create(**row)
        if not created:
            return
        changes = {chosen[1]: F(chosen[1]) + 1}
        if other[0].through.objects.filter(**row).delete()[0]:
            changes[other[1]] = F(other[1]) - 1
        target.update(**changes)

@login_required
def datasets(request):
    visible = visible_datasets(request.user)
    if request.method == 'POST':
        if 'like_file' in request.POST or 'dislike_file' in request.POST:
            action = 'like_file' if 'like_file' in request.POST else 'dislike_file'
            dataset = get_dataset_or_404(visible, request.POST[action])
            cast_vote(dataset, request.user, action == 'like_file')

        elif 'copy_to_favorites' in request.POST:
            get_dataset_or_404(visible, request.POST['copy_to_favorites']).FavoritedBy.add(request.user)

        elif 'remove_from_favorites' in request.POST:
            get_dataset_or_404(visible, request.POST['remove_from_favorites']).FavoritedBy.remove(request.user)

        elif 'delete_file' in request.POST:
            deletable = Datasets.objects.all() if request.user.is_superuser else Datasets.objects.filter(Username=request.user)
            get_dataset_or_404(deletable, request.POST['delete_file']).delete()

        # Handling download action
        elif 'download_file' in request.POST:
            dataset = get_dataset_or_404(visible, request.POST['download_file'])
            file_obj, error = open_dataset(dataset)
            if error:
                messages.error(request, error)
                return redirect('datasets')
            return FileResponse(file_obj, as_attachment=True, filename=dataset.Name)

        else:
            error = upload_dataset(request)
            if error:
                messages.error(request, error)

        return redirect('datasets')  # Redirect to avoid resubmission of form

    context = {
        'public_datasets': Datasets.objects.filter(Repository='public'),
        'private_datasets': Datasets.objects.filter(Username=request.user, Repository='private'),
        'favorite_datasets': visible.filter(FavoritedBy=request.user),
        'datastores': Datastores.objects.all(),
        'username': request.user.username,  # Include username in the context
    }

    return render(request, 'datasets.html', context)

def read_results(dataset):
    return read_dataset(dataset, load_results, settings.ANALYSIS_MAX_ROWS, settings.ANALYSIS_MAX_METHODS,
                        settings.ANALYSIS_MAX_CLASSES, settings.ANALYSIS_MAX_CELLS)

@login_required
def dataset_analysis(request, dataset_id):
    dataset = get_dataset_or_404(visible_datasets(request.user), dataset_id)
    context = {'dataset': dataset, 'username': request.user.username}
    results, problems = read_results(dataset)
    if problems:
        return render(request, 'analysis.html', {**context, 'problems': problems})

    context['unavailable'] = results['problems']
    context['confidence_problems'] = results['confidence_problems']
    context['probability_problems'] = results['probability_problems']
    if results['ood']:
        is_ood, scores = results['ood']
        inverted = request.GET.getlist('invert')
        selected = request.GET.get('method')
        if selected not in scores:
            selected = next(iter(scores))
        context['methods'] = [{'name': name, 'inverted': name in inverted, 'selected': name == selected,
                               **summarize(is_ood, values, name in inverted)} for name, values in scores.items()]
        context['chart'] = {'method': selected, **analyze_method(is_ood, scores[selected], selected in inverted)}

    if results['classification']:
        data = results['classification']
        matrices = {name: count_matrix(data['y_true'], predicted, len(data['classes']))
                    for name, predicted in data['models'].items()}
        selected = request.GET.get('model')
        if selected not in matrices:
            selected = next(iter(matrices))
        context['models'] = [{'name': name, 'selected': name == selected, **summarize_model(matrix)}
                             for name, matrix in matrices.items()]
        classes = describe_classes(matrices[selected], data['classes'])
        actual = [row for row in classes if row['support']]
        context['classification'] = {
            'model': selected,
            'classes': classes,
            'n_samples': len(data['y_true']),
            'excluded': data['excluded'],
            'n_actual': len(actual),
            'largest': max(actual, key=lambda row: row['support']),
            'smallest': min(actual, key=lambda row: row['support']),
            'never_actual': [row['name'] for row in classes if not row['support']],
            'never_predicted': [row['name'] for row in classes if row['precision'] is None],
        }
        correct = {name: data['models'][name] == data['y_true'] for name in results['confidence']}
        context['confidence_models'] = [
            {'name': name, 'selected': name == selected, **summarize_confidence(correct[name], values)}
            for name, values in results['confidence'].items()]
        if selected in correct:
            context['calibration'] = {'model': selected,
                                      **describe_model(correct[selected], results['confidence'][selected])}
        context['curve_models'] = list(results['probabilities'])
        if selected in results['probabilities']:
            probabilities = results['probabilities'][selected]
            rows, macro = describe_curves(data['y_true'], probabilities, data['classes'])
            context['curves'] = {'classes': rows, 'macro': macro}
            # Selected by position, because a class name can be any text
            by_position = {str(row['index']): row for row in rows if row['auroc'] is not None}
            if by_position:
                row = by_position.get(request.GET.get('class'), next(iter(by_position.values())))
                context['curve_data'] = {'model': selected, **row,
                                         **curve_points(data['y_true'] == row['index'], probabilities[row['index']])}
    return render(request, 'analysis.html', context)

@login_required
def dataset_overview(request, dataset_id):
    dataset = get_dataset_or_404(visible_datasets(request.user), dataset_id)
    context = {'dataset': dataset, 'username': request.user.username}
    table, problems = read_dataset(dataset, load_table, settings.ANALYSIS_MAX_ROWS, settings.ANALYSIS_MAX_COLUMNS,
                                   settings.ANALYSIS_MAX_CELLS)
    if problems:
        return render(request, 'overview.html', {**context, 'problems': problems})

    # Columns are selected by position, because names can repeat or be empty
    by_position = {str(i): column for i, column in enumerate(table['columns'])}
    numeric = numeric_columns(table['columns'])
    selected = by_position.get(request.GET.get('column'), (numeric or table['columns'])[0])
    chart = describe_chart(selected)
    chart_data = {'column': chart and {'name': selected['name'], **chart}, 'scatter': None}
    if len(numeric) > 1:
        axes = [by_position.get(request.GET.get(axis)) for axis in ('x', 'y')]
        axes = [column if column and column['type'] == 'numeric' else default for column, default in zip(axes, numeric)]
        context['axes'] = axes
        chart_data['scatter'] = scatter(*axes)
    return render(request, 'overview.html', {
        **context, 'table': table, 'selected': selected, 'numeric': numeric, 'chart_data': chart_data,
        'other_columns': [column for column in table['columns'] if column['top']],
        'correlation': correlate(table['columns']), 'missing_spellings': MISSING[1:],
    })

@login_required
def dataset_compare(request, dataset_id):
    visible = visible_datasets(request.user)
    dataset = get_dataset_or_404(visible, dataset_id)  # The reference file
    others = visible.filter(Name__iendswith='.csv').exclude(UUID=dataset.UUID)
    context = {'dataset': dataset, 'username': request.user.username,
               'others': others.select_related('Username').order_by('Name', 'Created')}
    if 'with' not in request.GET:
        return render(request, 'compare.html', context)
    current = context['current'] = get_dataset_or_404(visible, request.GET['with'])

    # shortcut: both files are held in memory at once, even without the cache of parsed files, so this page needs about
    # twice the memory of the others. Read them a few columns at a time when large files run out of memory
    tables, problems = [], []
    for role, file in (('reference', dataset), ('current', current)):
        table, errors = read_dataset(file, load_columns, settings.ANALYSIS_MAX_ROWS, settings.ANALYSIS_MAX_COLUMNS,
                                     settings.ANALYSIS_MAX_CELLS)
        tables.append(table)
        if errors:
            problems.append({'role': role, 'name': file.Name, 'errors': errors})
    if problems:
        return render(request, 'compare.html', {**context, 'problems': problems})

    reference, new = tables
    result = compare(reference, new)
    compared = [column for column in result['columns'] if column['kind']]
    context.update({
        'result': result, 'compared': compared, 'reference_rows': reference['n_rows'], 'current_rows': new['n_rows'],
        'blank_lines': reference['blank_lines'] + new['blank_lines'],
        'skipped': [column for column in result['columns'] if not column['kind']],
        'notes': [(column['name'], note) for column in result['columns'] for note in column['notes']],
    })
    if compared:
        # Selected by position, because a name can be any text
        by_position = {str(i): column for i, column in enumerate(compared)}
        selected = context['selected'] = by_position.get(request.GET.get('column'), compared[0])
        name = selected['name']
        data = drift_chart(reference['columns'][name], new['columns'][name], selected['kind'])
        if selected['kind'] == 'categorical':
            context['categories'] = data['rows']
        else:
            context['chart_data'] = data and {'name': name, **data}
    return render(request, 'compare.html', context)

MAX_OTHER_RESULTS = 4  # Bounds the memory and time of one request

@login_required
def dataset_results(request, dataset_id):
    visible = visible_datasets(request.user)
    dataset = get_dataset_or_404(visible, dataset_id)
    others = visible.filter(Name__iendswith='.csv').exclude(UUID=dataset.UUID)
    chosen = set(request.GET.getlist('with')) - {str(dataset.UUID)}
    context = {'dataset': dataset, 'username': request.user.username, 'chosen': chosen, 'max_others': MAX_OTHER_RESULTS,
               'others': others.select_related('Username').order_by('Name', 'Created')}
    if len(chosen) > MAX_OTHER_RESULTS:
        return render(request, 'results.html', {**context, 'too_many': True})
    # As keys, so a file that is given twice is read once
    files = dict.fromkeys([dataset, *(get_dataset_or_404(visible, other) for other in request.GET.getlist('with'))])

    inverted = request.GET.getlist('invert')
    tables = {kind: {'rows': [], 'samples': [], 'left_out': [], 'first': None} for kind in ('ood', 'classification')}
    failed = []
    first = {}  # The samples of the first file in each table
    for number, file in enumerate(files, 1):
        name = f'{number}. {file.Name}'  # Names can repeat
        results, problems = read_results(file)
        if not problems and not results['ood'] and not results['classification']:
            problems = dict.fromkeys(results['problems']['ood'] + results['problems']['classification'])
        if problems:
            failed.append({'name': name, 'problems': problems})
            continue
        for kind, table in tables.items():
            if not results[kind]:
                table['left_out'].append({'name': name, 'problems': results['problems'][kind]})
                continue
            rows = ood_rows(results, inverted) if kind == 'ood' else classification_rows(results)
            table['rows'] += [{'file': name, **row} for row in rows]
            samples = index_samples(results['samples'], id_only=kind == 'classification')
            if kind in first:
                table['samples'].append({'name': name, **compare_samples(first[kind], samples)})
            else:
                first[kind], table['first'] = samples, name
    for table in tables.values():
        table['unfair'] = any(file['status'] != 'same samples' for file in table['samples'])
    methods = {row['name']: row['inverted'] for row in tables['ood']['rows']}
    tables['ood']['rows'].sort(key=lambda row: -row['auroc'])
    tables['classification']['rows'].sort(key=lambda row: -row['accuracy'])
    return render(request, 'results.html', {**context, 'tables': tables, 'failed': failed, 'methods': methods.items()})

@login_required
def dataset_embedding(request, dataset_id):
    dataset = get_dataset_or_404(visible_datasets(request.user), dataset_id)
    context = {'dataset': dataset, 'username': request.user.username}
    table, problems = read_dataset(dataset, load_features, settings.ANALYSIS_MAX_ROWS, settings.ANALYSIS_MAX_FEATURES,
                                   settings.ANALYSIS_MAX_CELLS)
    if problems:
        return render(request, 'embedding.html', {**context, 'problems': problems})

    method = 'tsne' if request.GET.get('method') == 'tsne' else 'pca'
    scale = request.GET.get('scale')
    standardize = scale == 'standard' if scale in ('standard', 'none') else not table['same_scale']
    options = color_options(table)
    color = request.GET.get('color')
    if color not in options:
        color = default_color(table)
    context.update({
        'table': table, 'method': method, 'standardize': standardize, 'color': color, 'color_options': options,
        'perplexity': request.GET.get('perplexity', ''), 'tsne_points': MAX_TSNE_POINTS,
    })
    try:
        plot = project(table, method, standardize, context['perplexity'])
    except InvalidResults as e:
        return render(request, 'embedding.html', {**context, 'plot_problems': e.args})
    plot['data']['color'] = describe_colors(table, color, plot['kept'])
    return render(request, 'embedding.html', {**context, 'plot': plot})

@login_required
def workspaces(request):
    # Query the Metadata table for different categories
    public_datasets = Datasets.objects.filter(Repository='public')
    private_datasets = Datasets.objects.filter(Username=request.user, Repository='private')
    favorite_datasets = visible_datasets(request.user).filter(FavoritedBy=request.user)

    # Create a dictionary to pass the datasets to the template
    datasets = {
        'Public': public_datasets,
        'Private': private_datasets,
        'Favorites': favorite_datasets
    }

    context = {
        'datasets': datasets,
        'username': request.user.username,  # Include username in the context
        'vite_ready': settings.VITE_READY
    }

    return render(request, 'workspaces.html', context)

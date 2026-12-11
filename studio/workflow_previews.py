"""Frozen Prompt Studio previews at AI Toolkit's sampling boundary."""
import copy
import hashlib
from pathlib import Path
import secrets
import shutil
import time
import uuid

from .monitoring import read_json, write_json, run_config
from .comparisons import ComparisonReservation, generation_settings
from .integrations import request
from .results import checkpoint_info, run_root
from .store import Conflict


def freeze(manager, project):
    training = project['training']
    return freeze_selection(manager, project['model'], {
        **training.get('sample_workflow_settings', {}), 'workflow': training.get('sample_workflow_id')})


def freeze_selection(manager, model, selection):
    if manager.service.settings().get('integration') == 'standalone':
        raise ValueError('Connect to Prompt Studio to use workflow previews.')
    profiles = manager.workflow_catalog(model, training=True)
    profile = next((p for p in profiles if p['id'] == selection.get('workflow')), None)
    if not profile:
        raise ValueError('Select a compatible Create workflow for previews. Refresh workflows in Prompt Studio if needed.')
    return {'profile': copy.deepcopy(profile), 'endpoint': manager.service.settings()['prompt_studio_url'],
            'settings': {**generation_settings(profile, selection), 'prompt': '', 'baseline': False}}


def initialize_controls(root, training):
    path = root / 'preview-controls.json'
    if path.exists():
        controls = read_json(path)
        if 'revision' not in controls:
            raise ValueError('Saved sampling settings are unreadable. Restore preview-controls.json before resuming.')
        return controls
    frozen = read_json(root / 'workflow-preview.json')
    controls = {'revision': 1, 'toolkit': training.get('sample_toolkit', True),
                'workflow': training.get('sample_workflow', False),
                'profile_revision': 0 if frozen else None,
                'settings': frozen.get('settings') or {**training.get('sample_workflow_settings', {}),
                                                       'workflow': training.get('sample_workflow_id', '')}}
    write_json(path, controls)
    return controls


def frozen_profile(root, revision):
    if type(revision) is not int or revision < 0:
        raise ValueError('Invalid preview workflow revision')
    return read_json(root / ('workflow-preview.json' if revision == 0 else f'preview-profiles/{revision}.json'))


def update_controls(manager, job_id, value):
    job, root = run_root(manager.service.store, job_id)
    if manager.service.owner_url:
        return request(manager.service.owner_url + '/api/jobs/' + job_id + '/preview-controls', value)
    path = root / 'preview-controls.json'
    current = read_json(path)
    if not current or job['status'] != 'running':
        raise Conflict('Live sampling controls require a running trainer launched with preview controls.')
    if type(value.get('revision')) is not int or value['revision'] != current['revision']:
        raise Conflict('Sampling settings changed. Review the latest settings and try again.')
    updated = dict(current, revision=current['revision'] + 1)
    for key in ('toolkit', 'workflow'):
        if key in value:
            if type(value[key]) is not bool:
                raise ValueError('Preview methods must be checkbox values')
            updated[key] = value[key]
    selection = value.get('settings', current['settings'])
    if updated['workflow'] and not current['workflow'] and manager.service.settings().get('integration') == 'standalone':
        raise ValueError('Connect to Prompt Studio to use workflow previews.')
    if not isinstance(selection, dict):
        raise ValueError('Invalid preview workflow settings')
    frozen = None
    if 'settings' in value or (updated['workflow'] and updated['profile_revision'] is None):
        project = manager.frozen_project(job_id)
        frozen = freeze_selection(manager, project['model'], selection)
        updated.update(profile_revision=updated['revision'], settings=frozen['settings'])
    with manager.lock:
        if read_json(path) != current or manager.service.store.item('jobs', job_id)['status'] != 'running':
            raise Conflict('The run or sampling settings changed. Review the latest settings and try again.')
        if frozen:
            directory = root / 'preview-profiles'
            directory.mkdir(exist_ok=True)
            write_json(directory / f"{updated['revision']}.json", frozen)
        write_json(path, updated)
    return updated


def prepare_launch(manager, root, stop, revision=0):
    """Also used for resume: don't load training over unfinished preview work."""
    frozen = frozen_profile(root, revision)
    if not frozen:
        raise ValueError('The saved preview workflow is missing. Restore the run files before resuming.')
    endpoint = frozen['endpoint']
    capabilities = request(endpoint + '/promptstudio/lora-studio/capabilities')
    if capabilities.get('training_previews') != 1:
        raise ValueError('Update the Prompt Studio comparison bridge and restart ComfyUI before training with workflow previews.')
    reservation = ComparisonReservation(endpoint, uuid.uuid4().hex, stop.is_set)
    try:
        if not reservation.begin():
            raise RuntimeError('Training stopped before the preview GPU handoff')
        result = request(endpoint + '/promptstudio/lora-studio/generation/unload', {'token': reservation.token}, timeout=120)
        if result.get('unloaded') is not True:
            raise RuntimeError('Prompt Studio did not confirm model unload. Training was not started.')
    finally:
        reservation.close()


def generate(manager, job_id, value):
    job, root = run_root(manager.service.store, job_id)
    runtime = read_json(root / 'workflow-preview-runtime.json')
    token = value.get('token')
    if not isinstance(token, str) or not runtime.get('token') or not secrets.compare_digest(token, runtime['token']):
        raise ValueError('Invalid training preview request')
    if job['status'] != 'running' or manager.service.owner_url:
        raise Conflict('The training run is no longer active')
    previous = read_json(root / 'workflow-preview-request.json')
    if previous.get('request_id') and previous['request_id'] == value.get('request_id'):
        raise Conflict('This preview was already submitted. Check the saved run before retrying.')
    step = value.get('step')
    config = run_config(root, job)['config']
    process = config['process'][0]
    if type(step) is not int or not 0 <= step <= process['train']['steps']:
        raise ValueError('Invalid preview step')
    snapshot = root / 'workflow-preview.safetensors'
    if not snapshot.resolve().is_relative_to(root.resolve()) or not checkpoint_info(snapshot)[1]:
        raise ValueError('The training preview snapshot is missing or incomplete')
    revision = value.get('profile_revision', 0)
    frozen = frozen_profile(root, revision)
    if not frozen:
        raise ValueError('This run has no frozen preview workflow')
    output = (Path(process['training_folder']) / config['name'] / 'samples').resolve()
    if not output.is_relative_to((root / 'output').resolve()):
        raise ValueError('Invalid preview output folder')
    # Claim the request before any submission. Lost responses must never replay it.
    request_id = value.get('request_id')
    if not isinstance(request_id, str) or len(request_id) != 32 or any(c not in '0123456789abcdef' for c in request_id):
        raise ValueError('Invalid preview request identifier')
    with manager.lock:
        claim = root / 'workflow-preview-request.json'
        previous = read_json(claim)
        if previous.get('request_id') == request_id or previous.get('status') == 'running':
            raise Conflict('This preview was already submitted. Check the saved run before retrying.')
        identity = uuid.uuid4().hex
        record = {'request_id': request_id, 'comparison': identity, 'profile_revision': revision}
        write_json(claim, {**record, 'status': 'running'})
    directory = manager.directory(identity)
    try:
        (directory / 'weights').mkdir(parents=True)
        (directory / 'images').mkdir()
        destination = directory / 'weights' / 'snapshot.tmp'
        shutil.copyfile(snapshot, destination)
        if not checkpoint_info(destination)[1]:
            raise ValueError('Incomplete training preview snapshot')
        with destination.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        destination.replace(directory / 'weights' / (digest + '.safetensors'))
        samples = process['sample']['samples']
        data = {**frozen, 'id': identity, 'job': job_id, 'kind': 'training_preview', 'created': time.time(),
                'status': 'preparing', 'error': '', 'workflow_name': frozen['profile']['name'],
                'columns': [{'digest': digest, 'step': step, 'label': f'Step {step}'}],
                'cells': [{'id': uuid.uuid4().hex, 'column': 0, 'seed': process['sample']['seed'],
                           'prompt': sample['prompt'], 'status': 'pending', 'images': []} for sample in samples]}
        manager.save(data)
        manager.active.add(identity)
        manager.worker(identity, False, release_lock=False)
        finished = manager.load(identity)
        if finished['status'] != 'complete':
            raise RuntimeError('Prompt Studio workflow previews failed. Inspect the preview record and ComfyUI history before resuming training. ' + finished.get('error', ''))
        output.mkdir(parents=True, exist_ok=True)
        for index, cell in enumerate(finished['cells']):
            for number, name in enumerate(cell['images']):
                shutil.copyfile(directory / 'images' / name, output / f'ps-{request_id}-{number}_{step:09d}_{index}.png')
        write_json(claim, {**record, 'status': 'complete'})
        # Disposable copies of the live adapter, never retained training checkpoints.
        (directory / 'weights' / (digest + '.safetensors')).unlink(missing_ok=True)
        snapshot.unlink(missing_ok=True)
        return {'complete': True}
    except Exception:
        write_json(claim, {**record, 'status': 'failed'})
        raise

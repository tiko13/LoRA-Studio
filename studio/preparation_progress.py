"""Session-only preparation records. Private cache is purged on Studio startup."""
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
import threading
import time

_current = ContextVar('preparation_progress', default=None)


class PreparationProgress:
    def __init__(self, root, *, purge=True):
        self.root = root / 'preparation-cache'
        if self.root.is_symlink() or not self.root.resolve().is_relative_to(root.resolve()):
            raise ValueError('Preparation cache must stay inside the Studio data directory')
        self.root.mkdir(parents=True, exist_ok=True)
        if purge:
            # Only our cache files; never recursively remove a user data directory.
            for path in self.root.iterdir():
                if path.suffix in {'.json', '.tmp'} and path.is_file():
                    path.unlink()
        self.lock = threading.RLock()
        self.jobs = {}
        self.written = {}

    def flush(self, job_id, *, force=False):
        with self.lock:
            if not force and time.monotonic() - self.written.get(job_id, 0) < .5:
                return
            path = self.root / (job_id + '.json')
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.jobs[job_id], ensure_ascii=False), encoding='utf-8')
            temporary.replace(path)
            self.written[job_id] = time.monotonic()

    @contextmanager
    def track(self, job_id, images):
        with self.lock:
            self.jobs[job_id] = {'images': copy.deepcopy(images), 'stages': [], 'current': None, 'revision': 0}
        token = _current.set((self, job_id))
        try:
            self.flush(job_id, force=True)
            yield
        finally:
            try:
                with self.lock:
                    record = self.jobs[job_id]
                    for entry in record['stages']:
                        for request in entry['requests']:
                            if request['generation_phase'] != 'Response complete':
                                request['generation_phase'] = 'Ended without a complete response'
                    record['current'] = None
                    record['revision'] += 1
                    self.flush(job_id, force=True)
            finally:
                with self.lock:
                    self.jobs.pop(job_id, None)
                    self.written.pop(job_id, None)
                _current.reset(token)

    def snapshot(self, job_id):
        # Job identifiers are checked by Store at the HTTP boundary too.
        if not job_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in job_id):
            raise ValueError('Invalid preparation job')
        with self.lock:
            if job_id in self.jobs:
                return copy.deepcopy(self.jobs[job_id])
            path = self.root / (job_id + '.json')
            return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def update_images(images):
    current = _current.get()
    if current is None:
        return
    progress, job_id = current
    with progress.lock:
        record = progress.jobs[job_id]
        existing = {image['id']: index for index, image in enumerate(record['images'])}
        for image in images:
            if image['id'] in existing:
                index = existing[image['id']]
                record['images'][index] = {**record['images'][index], **copy.deepcopy(image)}
            else:
                record['images'].append(copy.deepcopy(image))
        record['revision'] += 1
        progress.flush(job_id, force=True)


def stage(label, image=None, *, original=False):
    current = _current.get()
    if current is None:
        return
    progress, job_id = current
    with progress.lock:
        record = progress.jobs[job_id]
        entry = {'label': label, 'image_id': image['id'] if image else None,
                 'original': original, 'started': time.time(), 'requests': []}
        record['stages'].append(entry)
        record['current'] = len(record['stages']) - 1
        record['revision'] += 1
        progress.flush(job_id, force=True)


def begin_request():
    """Keep each inference attempt separate, including formatter retries."""
    current = _current.get()
    if current is None:
        return None
    progress, job_id = current
    with progress.lock:
        record = progress.jobs[job_id]
        if record['current'] is None:
            return None
        entry = {'reasoning': '', 'response': '', 'generation_phase': 'Waiting for response'}
        record['stages'][record['current']]['requests'].append(entry)
        record['revision'] += 1

    def receive(delta):
        with progress.lock:
            reasoning = delta.get('reasoning_content', delta.get('reasoning'))
            if isinstance(reasoning, str) and reasoning:
                entry['reasoning'] += reasoning
                entry['generation_phase'] = 'Thinking'
            content = delta.get('content')
            if isinstance(content, str) and content:
                entry['response'] += content
                entry['generation_phase'] = 'Writing response'
            record['revision'] += 1
            progress.flush(job_id)
    return receive


def finish_response(text):
    current = _current.get()
    if current is None:
        return text
    progress, job_id = current
    with progress.lock:
        record = progress.jobs[job_id]
        if record['current'] is not None:
            requests = record['stages'][record['current']]['requests']
            if requests:
                requests[-1].update(response=str(text), generation_phase='Response complete')
                record['revision'] += 1
                progress.flush(job_id, force=True)
    return text

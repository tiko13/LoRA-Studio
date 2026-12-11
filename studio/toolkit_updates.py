"""Cached update discovery and explicit, idle-only AI Toolkit maintenance."""
import copy
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

from .monitoring import read_json, write_json
from .processes import running, terminate_tree
from .setup import runtime_check
from .store import Conflict

ACTIVE = {'queued', 'running'}


def environment(root):
    env = {k: v for k, v in os.environ.items() if k not in {
        'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONUSERBASE'}}
    env.update(GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1', PYTHONUNBUFFERED='1',
               PIP_NO_INPUT='1', UV_CACHE_DIR=str(root / 'cache'), PIP_CACHE_DIR=str(root / 'cache/pip'))
    return env


def update_method(target, python):
    # The manager always selects .venv before venv; it does not use arbitrary
    # configured interpreters (notably the community embedded installation).
    venv = target / ('.venv' if (target / '.venv').is_dir() else 'venv')
    expected = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python3')
    if (target / 'manager/__main__.py').is_file() and python == expected.absolute():
        return 'manager'
    if (target / 'requirements.txt').is_file():
        return 'requirements'
    raise ValueError('This installation has no supported updater. Update it with its installer, then check again.')


def check_toolkit_jobs(target):
    database = target / 'aitk_db.db'
    if not database.is_file():
        return
    try:
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
            # A queued job is saved work, not a running process. With every
            # queue stopped, Toolkit cannot start it until the user resumes.
            active = db.execute('SELECT 1 FROM Job WHERE status IN (?, ?) LIMIT 1',
                                ('running', 'stopping')).fetchone()
            queue = db.execute('SELECT 1 FROM Queue WHERE is_running = 1 LIMIT 1').fetchone()
        if active or queue:
            raise Conflict('Stop the AI Toolkit queue and finish its active jobs before updating.')
    except sqlite3.Error:
        raise Conflict('Could not verify AI Toolkit queue status. Close its UI and check its database before updating.') from None


class ToolkitUpdates:
    def __init__(self, service):
        self.service = service
        self.root = service.store.root / 'toolkit-update'
        self.root.mkdir(exist_ok=True)
        self.path = self.root / 'state.json'
        self.lock = threading.RLock()
        self.checking = False
        self.check_key = None
        self.check_result = {}
        self.job = read_json(self.path, {})
        if self.job.get('status') in ACTIVE and not service.owner_url:
            self.job.update(status='interrupted', phase='Update interrupted',
                            message='Studio stopped during the update. Keep training stopped and retry after the previous updater exits.')
            self._save()

    def _save(self):
        write_json(self.path, self.job)

    def _set(self, **values):
        with self.lock:
            self.job.update(values)
            self._save()

    def _paths(self, settings):
        if not settings['toolkit_path'] or not settings['toolkit_python']:
            raise ValueError('Select AI Toolkit and its Python executable in Settings.')
        target = Path(settings['toolkit_path']).resolve()
        python = Path(settings['toolkit_python']).absolute()
        if not (target / 'run.py').is_file() or not python.is_file() or not (target / '.git').exists():
            raise ValueError('Update checking requires a Git installation of AI Toolkit and its Python executable.')
        return target, python

    def _git(self, target, *args):
        git = shutil.which('git')
        if not git:
            raise ValueError('Install Git and restart LoRA Studio to check for updates.')
        result = subprocess.run([git, '-C', str(target), *args], capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=60, stdin=subprocess.DEVNULL,
                                env=environment(self.root), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError('Could not check the Git upstream. Check the network and branch tracking, then retry.')
        return result.stdout.strip()

    def _inspect(self, settings):
        target, python = self._paths(settings)
        method = update_method(target, python)
        self._git(target, 'fetch', '--quiet')
        current = self._git(target, 'rev-parse', 'HEAD')
        remote = self._git(target, 'rev-parse', '@{u}')
        ahead, behind = map(int, self._git(target, 'rev-list', '--left-right', '--count', 'HEAD...@{u}').split())
        dirty = bool(self._git(target, 'status', '--porcelain', '--untracked-files=no'))
        blocked = 'Save or stash local AI Toolkit changes before updating.' if dirty else (
            'The AI Toolkit branch has diverged. Resolve it manually before updating.' if ahead and behind else '')
        return {'status': 'available' if behind else 'current', 'available': bool(behind),
                'current': current, 'remote': remote, 'behind': behind, 'method': method,
                'blocked': blocked, 'checked': time.time(),
                'message': blocked or (f'{behind} new commit(s) available.' if behind else 'AI Toolkit code is up to date.')}

    def status(self, force=False):
        settings = self.service.settings()
        key = (settings['toolkit_path'], settings['toolkit_python'])
        with self.lock:
            if key != self.check_key and not self.checking:
                self.check_key, self.check_result = key, {}
            if (not self.service.owner_url and not self.checking and self.job.get('status') not in ACTIVE
                    and (force or time.time() - self.check_result.get('checked', 0) > 3600)):
                self.checking = True
                threading.Thread(target=self._check, args=(settings, key), daemon=True).start()
            result = copy.deepcopy(self.check_result) if key == self.check_key else {}
            result['checking'] = self.checking
            job = self.job if self.job.get('target') == settings['toolkit_path'] else {}
            result['job'] = copy.deepcopy(job)
            result['can_update'] = bool(result.get('available') or job.get('status') in {'failed', 'interrupted'}) and not result.get('blocked')
            result['settings_revision'] = settings['settings_revision']
            return result

    def _check(self, settings, key):
        try:
            result = self._inspect(settings)
        except (ValueError, RuntimeError) as exc:
            result = {'status': 'unknown', 'message': str(exc), 'checked': time.time()}
        except Exception:
            result = {'status': 'unknown', 'message': 'Update check failed or timed out. Check the network and retry.', 'checked': time.time()}
        with self.lock:
            self.check_key, self.check_result, self.checking = key, result, False

    def assert_idle(self):
        with self.lock:
            if (self.job.get('status') in ACTIVE or self.job.get('status') == 'interrupted' or
                    self.job.get('pid') and running(self.job['pid'])):
                raise Conflict('Finish or retry the AI Toolkit update before starting Studio jobs.')

    def start(self, revision):
        with self.service.lock, self.service.setup.lock, self.lock:
            if self.service.owner_url:
                raise Conflict('Update AI Toolkit from the main Studio server.')
            settings = self.service.settings()
            if revision != settings['settings_revision']:
                raise Conflict('Backend settings changed. Refresh status before updating.')
            if self.job.get('status') in ACTIVE:
                return self.status()
            if self.checking:
                raise Conflict('Wait for the update check to finish, then retry.')
            if self.job.get('pid') and running(self.job['pid']):
                raise Conflict('The previous updater may still be running. Wait for it to exit before retrying.')
            if (self.service.setup.state.get('install', {}).get('status') in ACTIVE or
                    (self.service.setup.process is not None and self.service.setup.process.poll() is None)):
                raise Conflict('Wait for AI Toolkit installation to finish.')
            if any(j['status'] in {'queued', 'running', 'stopping', 'paused', 'interrupted'} for j in self.service.store.items('jobs')):
                raise Conflict('Finish active jobs and resolve paused or interrupted runs before updating AI Toolkit.')
            target, python = self._paths(settings)
            method = update_method(target, python)
            check_toolkit_jobs(target)
            if not self.service.job_lock.acquire(blocking=False):
                raise Conflict('Wait for active Studio work to finish before updating AI Toolkit.')
            try:
                self.job = {'status': 'queued', 'phase': 'Preparing update', 'target': settings['toolkit_path'],
                            'started': time.time(), 'pid': None, 'message': 'Keep LoRA Studio open. The update continues if this panel is closed.'}
                self._save()
                threading.Thread(target=self._update, args=(settings, target, python, method), daemon=True).start()
            except BaseException:
                self.service.job_lock.release()
                raise
            return self.status()

    def _command(self, args, target, log):
        process = subprocess.Popen(args, cwd=target, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, env=environment(self.root),
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), start_new_session=os.name != 'nt')
        self._set(pid=process.pid)
        try:
            try:
                code = process.wait(timeout=7200)
            except subprocess.TimeoutExpired:
                terminate_tree(process)
                raise RuntimeError('Update timed out. Check toolkit-update/update.log in your private data folder before retrying.')
            if code:
                raise RuntimeError('Update failed. Check toolkit-update/update.log in your private data folder, resolve the error, then retry.')
        finally:
            if process.poll() is not None:
                self._set(pid=None)

    def _update(self, settings, target, python, method):
        try:
            self._set(status='running', phase='Checking update and local changes')
            report = self._inspect(settings)
            if report['blocked']:
                raise RuntimeError(report['blocked'])
            check_toolkit_jobs(target)
            with (self.root / 'update.log').open('ab') as log:
                if method == 'manager':
                    self._set(phase='Updating code and dependencies with AI Toolkit manager')
                    self._command([sys.executable, '-m', 'manager', 'update'], target, log)
                else:
                    self._set(phase='Updating AI Toolkit code')
                    self._command([shutil.which('git'), 'merge', '--ff-only', '@{u}'], target, log)
                    self._command([shutil.which('git'), 'submodule', 'update', '--init', '--recursive'], target, log)
                    self._set(phase='Installing updated Python requirements')
                    self._command([str(python), '-I', '-m', 'pip', 'install', '-r', 'requirements.txt', '--no-warn-script-location'], target, log)
            self._set(phase='Verifying updated revision and Python runtime')
            self._git(target, 'merge-base', '--is-ancestor', report['remote'], 'HEAD')
            runtime = runtime_check(str(python))
            if not runtime.get('available'):
                raise RuntimeError(runtime['reason'])
            commit = self._git(target, 'rev-parse', 'HEAD')
            with self.lock:
                self.check_result = {**report, 'status': 'current', 'available': False, 'current': commit,
                                     'behind': 0, 'checked': time.time(), 'message': 'AI Toolkit code is up to date.'}
            self._set(status='complete', phase='Update complete', finished=time.time(),
                      message=f'AI Toolkit updated to {commit[:12]}. Python runtime check passed. Training has not been run.')
        except Exception as exc:
            message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else 'Update could not finish. Check the private toolkit-update/update.log and retry.'
            self._set(status='failed', phase='Update failed', message=message, finished=time.time())
        finally:
            self.service.job_lock.release()

import os
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from studio.service import Service
from studio.store import Conflict
from studio.toolkit_updates import ToolkitUpdates, check_toolkit_jobs, update_method

ROOT = Path(__file__).resolve().parents[1] / 'internal-tests/artifacts/unit'


class ToolkitUpdateTests(unittest.TestCase):
    def setUp(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / 'backend'
        (self.target / '.git').mkdir(parents=True)
        (self.target / 'run.py').touch()
        (self.target / 'requirements.txt').touch()
        self.python = self.root / 'python.exe'
        self.python.touch()
        self.service = Service(self.root / 'data')
        self.settings = self.service.save_settings({'toolkit_path': str(self.target), 'toolkit_python': str(self.python)})
        self.updates = self.service.toolkit_updates
        self.report = {'status': 'available', 'available': True, 'current': 'a'*40, 'remote': 'b'*40,
                       'behind': 1, 'blocked': '', 'checked': time.time(), 'message': '1 new commit'}

    def run_update(self, method='requirements', command_error=None, runtime=True):
        self.service.job_lock.acquire()
        self.updates.job = {'target': str(self.target), 'status': 'queued'}
        with patch.object(self.updates, '_inspect', return_value=self.report), \
             patch.object(self.updates, '_command', side_effect=command_error) as command, \
             patch.object(self.updates, '_git', return_value='b'*40), \
             patch('studio.toolkit_updates.runtime_check', return_value={'available': runtime, 'reason': 'Runtime failed'}):
            self.updates._update(self.settings, self.target, self.python, method)
        self.assertFalse(self.service.job_lock.locked())
        return command

    def test_embedded_update_preserves_environment_and_verifies(self):
        calls = self.run_update().call_args_list
        self.assertEqual(calls[0].args[0][1:], ['merge', '--ff-only', '@{u}'])
        self.assertEqual(calls[-1].args[0][:5], [str(self.python), '-I', '-m', 'pip', 'install'])
        self.assertNotIn('reset', str(calls))
        self.assertNotIn('clean', str(calls))
        self.assertEqual(self.updates.job['status'], 'complete')
        self.assertEqual(ToolkitUpdates(self.service).job['status'], 'complete')
        self.assertEqual(self.service.settings()['toolkit_python'], str(self.python))

    def test_manager_is_used_only_for_its_selected_environment(self):
        (self.target / 'manager').mkdir()
        (self.target / 'manager/__main__.py').touch()
        (self.target / '.venv').mkdir()
        expected = self.target / ('.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python3')
        self.assertEqual(update_method(self.target, expected), 'manager')
        self.assertEqual(update_method(self.target, self.python), 'requirements')
        calls = self.run_update('manager').call_args_list
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0][1:], ['-m', 'manager', 'update'])

    def test_command_and_runtime_failures_never_report_success(self):
        self.run_update(command_error=RuntimeError('Installer failed'))
        self.assertEqual(self.updates.job['status'], 'failed')
        self.run_update(runtime=False)
        self.assertEqual(self.updates.job['status'], 'failed')
        self.assertEqual(self.updates.job['message'], 'Runtime failed')

    def test_local_changes_block_mutation(self):
        self.report['blocked'] = 'Save local changes first.'
        command = self.run_update()
        command.assert_not_called()
        self.assertEqual(self.updates.job['status'], 'failed')

    def test_verified_revision_is_required(self):
        self.service.job_lock.acquire()
        with patch.object(self.updates, '_inspect', return_value=self.report), \
             patch.object(self.updates, '_command'), \
             patch.object(self.updates, '_git', side_effect=RuntimeError('Revision not updated')):
            self.updates._update(self.settings, self.target, self.python, 'manager')
        self.assertEqual(self.updates.job['status'], 'failed')

    def test_active_jobs_stale_settings_and_installations_block_start(self):
        with self.assertRaisesRegex(Conflict, 'settings changed'):
            self.updates.start(-1)
        for status in ['running', 'queued', 'paused', 'interrupted']:
            with patch.object(self.service.store, 'items', return_value=[{'status': status}]), self.assertRaises(Conflict):
                self.updates.start(self.settings['settings_revision'])
        self.service.setup.state['install'] = {'status': 'running'}
        with self.assertRaisesRegex(Conflict, 'installation'):
            self.updates.start(self.settings['settings_revision'])

    def test_update_reserves_jobs_and_prevents_backend_changes(self):
        with patch('studio.toolkit_updates.threading.Thread'):
            result = self.updates.start(self.settings['settings_revision'])
            self.assertEqual(result['job']['status'], 'queued')
            self.assertTrue(self.service.job_lock.locked())
            with self.assertRaises(Conflict):
                self.service.new_job('unused', 'train', lambda *_: None)
            with self.assertRaises(Conflict):
                self.service.save_settings({'toolkit_path': 'different'})
            with self.assertRaises(Conflict):
                self.service.setup.start()
            self.assertEqual(self.updates.start(self.settings['settings_revision'])['job']['status'], 'queued')
        self.service.job_lock.release()

    def test_restart_marks_interrupted_and_does_not_duplicate_live_updater(self):
        self.updates.job = {'status': 'running', 'pid': 123, 'target': str(self.target)}
        self.updates._save()
        recovered = ToolkitUpdates(self.service)
        self.assertEqual(recovered.job['status'], 'interrupted')
        with patch('studio.toolkit_updates.running', return_value=True), self.assertRaisesRegex(Conflict, 'still be running'):
            recovered.start(self.settings['settings_revision'])
        with self.assertRaises(Conflict):
            recovered.assert_idle()

    def test_check_runs_in_background_and_is_cached(self):
        started, release = threading.Event(), threading.Event()
        def inspect(_):
            started.set()
            release.wait(3)
            return self.report
        with patch.object(self.updates, '_inspect', side_effect=inspect) as inspect_mock:
            self.assertTrue(self.updates.status()['checking'])
            self.assertTrue(started.wait(1))
            self.assertTrue(self.updates.status()['checking'])
            release.set()
            for _ in range(100):
                if not self.updates.checking:
                    break
                time.sleep(.01)
            self.assertTrue(self.updates.status()['available'])
            self.assertEqual(inspect_mock.call_count, 1)

    def test_unknown_check_does_not_claim_up_to_date_or_leak_output(self):
        with patch.object(self.updates, '_inspect', side_effect=subprocess.TimeoutExpired('private', 60)):
            self.updates._check(self.settings, (str(self.target), str(self.python)))
        self.assertEqual(self.updates.check_result['status'], 'unknown')
        self.assertNotIn('private', self.updates.check_result['message'])

    def test_changed_selection_does_not_receive_old_check(self):
        self.updates.check_key = ('old', 'old')
        self.updates.check_result = self.report
        self.updates.checking = True
        self.assertNotIn('available', self.updates.status())

    def test_git_check_distinguishes_behind_dirty_and_divergence(self):
        for counts, dirty, blocked in [('0 2', '', False), ('1 2', '', True), ('0 2', ' M source.py', True), ('1 0', '', False)]:
            with patch.object(self.updates, '_git', side_effect=['', 'a'*40, 'b'*40, counts, dirty]):
                report = self.updates._inspect(self.settings)
            self.assertEqual(bool(report['blocked']), blocked)
            self.assertEqual(report['available'], counts != '1 0')

    def test_external_toolkit_queue_blocks_update(self):
        database = self.target / 'aitk_db.db'
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE Job (status TEXT)')
            db.execute('CREATE TABLE Queue (is_running INTEGER)')
            db.execute("INSERT INTO Job VALUES ('running')")
        with self.assertRaisesRegex(Conflict, 'queue'):
            check_toolkit_jobs(self.target)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('DELETE FROM Job')
        check_toolkit_jobs(self.target)

    def test_stopped_toolkit_queue_preserves_waiting_jobs_and_allows_update(self):
        database = self.target / 'aitk_db.db'
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE Job (status TEXT)')
            db.execute('CREATE TABLE Queue (is_running INTEGER)')
            db.execute("INSERT INTO Job VALUES ('queued')")
            db.execute('INSERT INTO Queue VALUES (0)')
        with patch('studio.toolkit_updates.threading.Thread'):
            result = self.updates.start(self.settings['settings_revision'])
        self.assertEqual(result['job']['status'], 'queued')
        self.service.job_lock.release()
        self.run_update().assert_called()
        self.assertEqual(self.updates.job['status'], 'complete')
        with closing(sqlite3.connect(database)) as db:
            self.assertEqual(db.execute('SELECT status FROM Job').fetchall(), [('queued',)])
            self.assertEqual(db.execute('SELECT is_running FROM Queue').fetchall(), [(0,)])

    def test_running_or_stopping_toolkit_jobs_block_even_with_queue_stopped(self):
        database = self.target / 'aitk_db.db'
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE Job (status TEXT)')
            db.execute('CREATE TABLE Queue (is_running INTEGER)')
            db.execute('INSERT INTO Queue VALUES (0)')
        for status in ('running', 'stopping'):
            with self.subTest(status=status):
                with closing(sqlite3.connect(database)) as db, db:
                    db.execute('DELETE FROM Job')
                    db.execute('INSERT INTO Job VALUES (?)', (status,))
                with self.assertRaisesRegex(Conflict, 'active jobs'):
                    self.updates.start(self.settings['settings_revision'])

    def test_enabled_toolkit_queue_blocks_waiting_jobs_and_empty_queue(self):
        database = self.target / 'aitk_db.db'
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE Job (status TEXT)')
            db.execute('CREATE TABLE Queue (is_running INTEGER)')
            db.execute('INSERT INTO Queue VALUES (1)')
        for queued in (False, True):
            with self.subTest(queued=queued):
                if queued:
                    with closing(sqlite3.connect(database)) as db, db:
                        db.execute("INSERT INTO Job VALUES ('queued')")
                with self.assertRaisesRegex(Conflict, 'Stop the AI Toolkit queue'):
                    self.updates.start(self.settings['settings_revision'])

    def test_queue_resumed_during_update_check_blocks_mutation(self):
        database = self.target / 'aitk_db.db'
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE Job (status TEXT)')
            db.execute('CREATE TABLE Queue (is_running INTEGER)')
            db.execute("INSERT INTO Job VALUES ('queued')")
            db.execute('INSERT INTO Queue VALUES (0)')
        check_toolkit_jobs(self.target)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('UPDATE Queue SET is_running = 1')
        self.run_update().assert_not_called()
        self.assertEqual(self.updates.job['status'], 'failed')

    def test_unreadable_toolkit_queue_still_blocks_update(self):
        (self.target / 'aitk_db.db').write_bytes(b'invalid database')
        with self.assertRaisesRegex(Conflict, 'Could not verify'):
            check_toolkit_jobs(self.target)

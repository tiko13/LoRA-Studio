from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from studio.comparisons import Comparisons, cell_graph, supported_profile
from studio.domain import normalize_project
from studio.monitoring import read_json, write_json
from studio.results import results
from studio.service import Service
from studio.store import Conflict
from studio.trainer import config_for
from studio.workflow_previews import freeze, generate, initialize_controls, prepare_launch, update_controls
from studio.toolkit_preview_runner import sample_with_workflow
from tests.test_comparisons import profile
from tests.test_results import fixture, weights, TEST_ROOT


class WorkflowPreviewCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name))
        self.manager = Comparisons(self.service, 'http://127.0.0.1:8787')
        self.job, self.root, self.output = fixture(self.service.store)
        self.job['status'] = 'running'
        self.service.store.put_item('jobs', self.job)
        self.project = normalize_project({'sample_prompts': 'A synthetic blue square', 'training': {
            'sample_workflow': True, 'sample_workflow_id': profile()['id']}})
        config = config_for(self.project, self.root/'dataset', self.root/'output', self.job['id'])
        write_json(self.root/'config.json', config)
        self.frozen = {'profile': supported_profile(profile(), 'krea2'), 'endpoint': 'http://127.0.0.1:8188',
                       'settings': {'models': {}, 'loader': '3', 'strength': 1, 'prompt': ''}}
        write_json(self.root/'workflow-preview.json', self.frozen)
        write_json(self.root/'workflow-preview-runtime.json', {'token': 'synthetic-token'})
        weights(self.root/'workflow-preview.safetensors')
        self.value = {'token': 'synthetic-token', 'request_id': 'a'*32, 'step': 25}

    def test_defaults_choices_and_sampling_gate(self):
        project = normalize_project({})
        self.assertTrue(project['training']['sample_toolkit'])
        self.assertFalse(project['training']['sample_workflow'])
        for toolkit, workflow, disabled in [(True, False, False), (False, True, False),
                                           (True, True, False), (False, False, True)]:
            project['training'].update(sample_toolkit=toolkit, sample_workflow=workflow)
            config = config_for(project, 'dataset', 'output', 'test')
            self.assertEqual(config['config']['process'][0]['train']['disable_sampling'], disabled)
        project['training'].update(sample_every=0, sample_workflow=True)
        self.assertTrue(config_for(project, 'dataset', 'output', 'test')['config']['process'][0]['train']['disable_sampling'])
        with self.assertRaises(ValueError):
            normalize_project({'training': {'sample_toolkit': 'false'}})
        saved = normalize_project({**self.project, 'training': {**self.project['training'], 'sample_workflow': False}})
        self.assertEqual(saved['training']['sample_workflow_id'], profile()['id'])

    def test_freeze_uses_compatible_catalog_and_copies_profile(self):
        selected = supported_profile(profile(), 'krea2')
        with patch.object(self.manager, 'workflow_catalog', return_value=[selected]) as catalog:
            frozen = freeze(self.manager, self.project)
        catalog.assert_called_once_with('krea2', training=True)
        selected['snapshot']['output'].clear()
        self.assertTrue(frozen['profile']['snapshot']['output'])
        with patch.object(self.manager, 'workflow_catalog', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'compatible'):
                freeze(self.manager, self.project)

    def test_old_bridge_cannot_enable_training_previews(self):
        with patch('studio.comparisons.request', return_value={'version': 1, 'generation_reservation': 1}):
            with self.assertRaisesRegex(ValueError, 'Install/update'):
                self.manager.workflow_catalog('krea2', training=True)

    def test_running_trainer_picks_up_enabled_method_without_relaunch(self):
        project = normalize_project({'training': {'sample_toolkit': False}})
        (self.root/'workflow-preview.json').unlink()
        write_json(self.root/'config.json', config_for(project, self.root/'dataset', self.root/'output', self.job['id']))
        # A controlled trainer exposes the same sample hook without loading models.
        backend = self.root/'synthetic-toolkit'
        hooks = backend/'jobs/process'
        hooks.mkdir(parents=True)
        (hooks/'BaseSDTrainProcess.py').write_text(
            "class BaseSDTrainProcess:\n    def sample(self, step=None, is_first=False):\n        print('native sample', step, flush=True)\n")
        (backend/'run.py').write_text("""import json, sys, time
from pathlib import Path
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
def main():
    config = Path(sys.argv[1])
    assert not json.loads(config.read_text())['config']['process'][0]['train']['disable_sampling']
    trainer = BaseSDTrainProcess()
    trainer.sample(0)
    root = config.parent.parent
    (root/'ready').touch()
    deadline = time.monotonic() + 10
    while not (root/'continue').exists() and time.monotonic() < deadline:
        time.sleep(.025)
    trainer.sample(25)
""")
        weights(self.output/'synthetic.safetensors')
        self.service.comparisons = self.manager
        self.addCleanup(self.service.monitor.close)
        settings = {**self.service.settings(), 'toolkit_path': str(backend), 'toolkit_python': sys.executable}
        with ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(self.service.launch_training, self.job, threading.Event(), self.root, settings, project)
            deadline = time.monotonic() + 10
            while not (self.root/'ready').exists() and not run.done() and time.monotonic() < deadline:
                time.sleep(.025)
            try:
                self.assertTrue((self.root/'ready').exists())
                update_controls(self.manager, self.job['id'], {'revision': 1, 'toolkit': True})
            finally:
                (self.root/'continue').touch()
            run.result(timeout=10)
        log = (self.root/'training.log').read_text()
        self.assertNotIn('native sample 0', log)
        self.assertIn('native sample 25', log)

    def test_launch_and_resume_require_acknowledged_gpu_release(self):
        reservation = Mock()
        reservation.token = 'lease'
        reservation.begin.return_value = True
        for response in ({'unloaded': True}, {}):
            with patch('studio.workflow_previews.ComparisonReservation', return_value=reservation), patch(
                    'studio.workflow_previews.request', side_effect=[{'training_previews': 1}, response]):
                if response:
                    prepare_launch(self.manager, self.root, threading.Event())
                else:
                    with self.assertRaisesRegex(RuntimeError, 'not confirm'):
                        prepare_launch(self.manager, self.root, threading.Event())
        self.assertEqual(reservation.close.call_count, 2)

    def test_interrupted_preview_can_be_cleaned_up_after_remote_drain(self):
        data = {**self.frozen, 'id': 'b'*32, 'status': 'interrupted'}
        with patch('studio.comparisons.request', side_effect=[{'queue_running': [], 'queue_pending': []}, {'reserved': False}]):
            self.assertTrue(self.manager.preview_idle(data))
        with patch('studio.comparisons.request', side_effect=[{'queue_running': [['synthetic']]}, {'reserved': False}]):
            self.assertFalse(self.manager.preview_idle(data))
        with patch('studio.comparisons.request', side_effect=RuntimeError('offline')):
            with self.assertRaisesRegex(Conflict, 'Reconnect Prompt Studio'):
                self.manager.preview_idle(data)

    def completed_worker(self, identity, prepare, *, release_lock):
        self.assertFalse(release_lock)
        data = self.manager.load(identity)
        for cell in data['cells']:
            name = cell['id']+'.png'
            (self.manager.directory(identity)/'images'/name).write_bytes(b'synthetic image')
            cell.update(status='complete', images=[name])
        data['status'] = 'complete'
        self.manager.save(data)

    def test_generation_uses_frozen_prompts_and_saves_exact_step_results(self):
        weights(self.output/'lora_results-run_000000025.safetensors', 25)
        self.service.job_lock.acquire()
        with patch.object(self.manager, 'worker', side_effect=self.completed_worker):
            self.assertEqual(generate(self.manager, self.job['id'], self.value), {'complete': True})
        self.assertTrue(self.service.job_lock.locked())
        self.service.job_lock.release()
        saved = self.manager.load(read_json(self.root/'workflow-preview-request.json')['comparison'])
        graph = cell_graph(saved, saved['cells'][0], 'registered')
        self.assertEqual(graph['1']['inputs']['prompt'], 'A synthetic blue square')
        self.assertEqual(graph['4']['inputs']['seed'], self.project['training']['seed'])
        self.assertEqual(len(results(self.service.store, self.job['id'])['checkpoints'][0]['previews']), 1)
        self.assertEqual(self.manager.list(self.job['id']), [])
        with self.assertRaises(Conflict):
            generate(self.manager, self.job['id'], self.value)

    def test_authentication_and_failed_request_never_report_success(self):
        with self.assertRaisesRegex(ValueError, 'Invalid training'):
            generate(self.manager, self.job['id'], {**self.value, 'token': 'old-attempt'})
        with patch.object(self.manager, 'worker'):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                generate(self.manager, self.job['id'], self.value)
        self.assertEqual(read_json(self.root/'workflow-preview-request.json')['status'], 'failed')

    def test_worker_unloads_before_releasing_reservation_and_keeps_training_lock(self):
        calls = []
        def remote(url, payload=None, **kwargs):
            action = url.rsplit('/', 1)[-1]
            calls.append(action)
            if action == 'begin': return {'token': 'lease', 'active': True}
            if action == 'register': return {'checkpoint_id': 'registered'}
            if action == 'prompt': return {'prompt_id': 'submitted'}
            if action == 'unload': return {'unloaded': True}
            if action == 'end': return {}
            self.fail('Unexpected request')
        def collect(data, cell):
            name = cell['id']+'.png'
            (self.manager.directory(data['id'])/'images'/name).write_bytes(b'synthetic')
            cell.update(status='complete', images=[name])
        self.service.job_lock.acquire()
        with patch('studio.comparisons.request', side_effect=remote), patch.object(self.manager, 'wait_cell', side_effect=collect):
            generate(self.manager, self.job['id'], self.value)
        self.assertEqual(calls, ['begin', 'register', 'prompt', 'unload', 'end'])
        self.assertTrue(self.service.job_lock.locked())
        self.service.job_lock.release()

    def test_runner_orders_native_then_offload_workflow_restore_and_stops_on_failure(self):
        controls = initialize_controls(self.root, self.project['training'])
        events = []
        trainer = Mock()
        trainer.accelerator.is_main_process = True
        trainer.step_num = 25
        trainer.network.save_weights.side_effect = lambda path, **kw: (events.append('snapshot'), weights(Path(path)))
        trainer.sd.set_device_state_preset.side_effect = lambda preset: events.append(preset)
        trainer.sd.restore_device_state.side_effect = lambda: events.append('restore')
        original = lambda *args: events.append('native')
        runtime = {'root': str(self.root), 'origin': self.manager.origin,
                   'job': self.job['id'], 'token': 'synthetic'}
        modules = {'torch': SimpleNamespace(float16='float16'), 'toolkit': SimpleNamespace(),
                   'toolkit.basic': SimpleNamespace(flush=lambda: None)}
        with patch.dict(sys.modules, modules), patch('studio.integrations.request', return_value={'complete': True}):
            sample_with_workflow(trainer, original, runtime, 25)
        self.assertEqual(events, ['native', 'snapshot', 'unload', 'restore'])
        events.clear()
        update_controls(self.manager, self.job['id'], {'revision': controls['revision'], 'toolkit': False})
        with patch.dict(sys.modules, modules), patch('studio.integrations.request', side_effect=RuntimeError('lost response')):
            with self.assertRaisesRegex(RuntimeError, 'lost response'):
                sample_with_workflow(trainer, original, runtime, 50)
        self.assertEqual(events, ['snapshot', 'unload'])

    def test_change_at_boundary_and_resume_from_raw_only(self):
        (self.root/'workflow-preview.json').unlink()
        write_json(self.root/'manifest.json', {'project': self.project})
        initial = initialize_controls(self.root, {})
        self.assertTrue(initial['toolkit'])
        self.assertFalse(initial['workflow'])
        trainer = Mock()
        runtime = {'root': str(self.root)}
        selection = {'workflow': profile()['id'], 'strength': .65, 'steps': 13, 'cfg': 2.5}
        def enable_at_native_sample(*args):
            with patch.object(self.manager, 'workflow_catalog', return_value=[supported_profile(profile(), 'krea2')]):
                update_controls(self.manager, self.job['id'], {'revision': 1, 'settings': selection, 'workflow': True})
        sample_with_workflow(trainer, enable_at_native_sample, runtime, 1)
        trainer.network.save_weights.assert_not_called()
        enabled = initialize_controls(self.root, {})
        self.assertEqual(enabled['settings']['steps'], 13)
        with self.assertRaises(Conflict):
            update_controls(self.manager, self.job['id'], {'revision': 1, 'toolkit': False})
        disabled = update_controls(self.manager, self.job['id'], {'revision': 2, 'toolkit': False, 'workflow': False})
        original = Mock()
        sample_with_workflow(trainer, original, runtime, 2)
        original.assert_not_called()
        self.assertEqual(disabled, initialize_controls(self.root, self.project['training']))
        # A submitted boundary still uses its chosen graph after a settings edit.
        with patch.object(self.manager, 'workflow_catalog', return_value=[supported_profile(profile(), 'krea2')]):
            update_controls(self.manager, self.job['id'], {'revision': 3, 'settings': {**selection, 'steps': 22}})
        with patch.object(self.manager, 'worker', side_effect=self.completed_worker):
            generate(self.manager, self.job['id'], {**self.value, 'profile_revision': enabled['profile_revision']})
        saved = self.manager.load(read_json(self.root/'workflow-preview-request.json')['comparison'])
        graph = cell_graph(saved, saved['cells'][0], 'registered')
        self.assertEqual(graph['4']['inputs']['steps'], 13)
        self.assertEqual(graph['4']['inputs']['cfg'], 2.5)
        self.assertEqual(graph['lora_studio_'+saved['id']]['inputs']['strength'], .65)
        with patch.object(self.manager, 'workflow_catalog', side_effect=AssertionError('unexpected rediscovery')):
            again = update_controls(self.manager, self.job['id'], {'revision': 4, 'workflow': True})
        self.assertFalse(again['toolkit'])
        self.assertEqual(again['settings']['steps'], 22)


if __name__ == '__main__':
    unittest.main()

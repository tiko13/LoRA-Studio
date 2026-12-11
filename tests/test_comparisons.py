import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from studio.comparisons import Comparisons, cell_graph, supported_profile
from studio.integrations import IntegrationHTTPError
from studio.service import Service
from studio.store import Conflict
from tests.test_results import fixture, weights, TEST_ROOT


def profile():
    return {'id': 'workflows/[PS] Synthetic.json', 'name': 'Synthetic Create', 'kind': 'create',
        'promptNodeId': '1', 'resultNodeIds': ['5'], 'loraNodes': [{'id': '3', 'loraType': 'Krea2'}],
        'modelNodes': [{'id': '2', 'modelType': 'Krea2', 'modelName': 'Krea2/synthetic.safetensors',
                        'choices': [{'name': 'Krea2/synthetic.safetensors'}]}],
        'samplingNodes': [{'id': '4'}], 'snapshot': {'output': {
            '1': {'class_type': 'KCPP_PromptAmplify', 'inputs': {'prompt': 'synthetic', 'slot_name': 'Test'}},
            '2': {'class_type': 'KCPP_PromptStudioModelLoader', 'inputs': {'model_type': 'Krea2', 'unet_name': 'Krea2/synthetic.safetensors'}},
            '3': {'class_type': 'KCPP_PromptStudioLoraLoader', 'inputs': {'model': ['2', 0], 'lora_type': 'Krea2', 'lora_stack_json': '[{"name":"support","strength":0.7}]'}},
            '4': {'class_type': 'KCPP_PromptStudioSampler', 'inputs': {'model': ['3', 0], 'positive': ['1', 0], 'seed': 1, 'steps': 20, 'cfg': 1}},
            '5': {'class_type': 'SaveImage', 'inputs': {'images': ['4', 0]}}}}}


class ComparisonCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name))
        self.job, self.run, self.output = fixture(self.service.store)
        (self.run/'manifest.json').write_text(json.dumps({'project': {'model': 'krea2', 'trigger': 'synthetic'}}))
        weights(self.output/'lora_results-run_25.safetensors', 25)
        weights(self.output/'lora_results-run.safetensors', 100)
        self.manager = Comparisons(self.service, 'http://127.0.0.1:8787')
        self.catalog = {'workflows': [supported_profile(profile(), 'krea2')]}
        self.value = {'workflow': profile()['id'], 'checkpoints': ['output/lora_results-run/lora_results-run_25.safetensors',
            'output/lora_results-run/lora_results-run.safetensors'], 'prompt': 'A synthetic blue square',
            'seeds': [42, 123], 'strength': 0.75, 'baseline': True}

    def create(self):
        with patch.object(self.manager, 'catalog', return_value=self.catalog), patch.object(self.manager, 'launch'):
            data = self.manager.start(self.job['id'], self.value)
        self.service.job_lock.release()
        return self.manager.load(data['id'])

    def continue_run(self):
        self.job['continuations'] = [{'from_step': 100, 'total': 150, 'created': time.time()}]
        self.service.store.put_item('jobs', self.job)
        folder = self.run / 'output/continuation-1' / self.output.name
        folder.mkdir(parents=True)
        for step in (100, 125, 150):
            weights(folder / f'checkpoint_{step:09}.safetensors', step)
        (folder / 'incomplete.safetensors').write_bytes(b'partial')
        return folder

    def test_three_frozen_shots_share_a_seed_and_mix_caption_sources(self):
        manifest = {'project': {'model': 'krea2', 'trigger': 'synth-person'}, 'images': [
            {'caption': 'synth-person, wearing a canvas jacket, beside a white wall.', 'manual': True},
            {'caption': 'synth-person, smiling in soft daylight.', 'manual': True},
            {'caption': 'synth-person, standing by the steps, in a tiled courtyard.',
             'caption_facts': [{'attribute': 'pose', 'text': 'standing by the steps'},
                               {'attribute': 'background', 'text': 'in a tiled courtyard'}]},
            {'included': False, 'caption': 'synth-person, wearing a paper crown.'}]}
        (self.run / 'manifest.json').write_text(json.dumps(manifest))
        with patch.object(self.manager, 'workflow_catalog', return_value=self.catalog['workflows']):
            self.catalog = self.manager.catalog(self.job['id'])
        prompts = self.catalog['prompts']
        for text, frame in zip(prompts, ['Face close-up', 'Medium waist-up portrait', 'Full-body picture']):
            self.assertIn(frame, text)
            self.assertIn('synth-person', text)
            self.assertNotIn('paper crown', text)
            self.assertGreaterEqual(sum(any(word in text for word in group) for group in
                [('canvas jacket', 'white wall'), ('smiling', 'soft daylight'), ('steps', 'courtyard')]), 2)
        del self.value['prompt'], self.value['seeds']
        data = self.create()
        self.assertEqual(data['settings']['seeds'], [42])
        self.assertEqual(len(data['cells']), 9)
        for cell in data['cells']:
            graph = cell_graph(data, cell)
            self.assertEqual(graph['1']['inputs']['prompt'], prompts[cell['prompt_index']])
            self.assertEqual(graph['4']['inputs']['seed'], 42)
            color = ['red', 'green', 'blue'][cell['prompt_index']]
            name = cell['id'] + '.png'
            Image.new('RGB', (32, 32), color).save(self.manager.directory(data['id'])/'images'/name)
            cell.update(images=[name], status='complete')
        self.manager.save({**data, 'status': 'complete'})
        with Image.open(self.manager.composite(data['id'])) as grid:
            self.assertEqual(grid.height, 960)
            self.assertEqual([grid.getpixel((228, 195+i*300)) for i in range(3)],
                             [(255, 0, 0), (0, 128, 0), (0, 0, 255)])
        self.continue_run()
        options = self.manager.extension_options(data['id'])
        self.assertEqual(options['rows'], 3)
        chosen = options['checkpoints'][0]['path']
        with patch('studio.comparisons.MAX_CELLS', 11), self.assertRaisesRegex(ValueError, 'at most'):
            self.manager.extend(data['id'], [chosen])
        with patch.object(self.manager, 'launch'):
            extended = self.manager.extend(data['id'], [chosen])
            self.service.job_lock.release()
            copied = self.manager.action(data['id'], 'rerun')
            self.service.job_lock.release()
        for record in [self.manager.load(extended['id']), self.manager.load(copied['id'])]:
            self.assertEqual([cell_graph(record, c)['1']['inputs']['prompt'] for c in record['cells']], prompts*4)

    def test_legacy_saved_grid_keeps_its_prompt_and_seeds(self):
        data = self.create()
        data['settings']['prompt'], = data['settings'].pop('prompts')
        for cell in data['cells']:
            del cell['prompt_index']
        self.manager.save({**data, 'status': 'complete'})
        self.assertEqual(self.manager.extension_options(data['id'])['rows'], 2)
        with patch.object(self.manager, 'launch'):
            copied = self.manager.action(data['id'], 'rerun')
            self.service.job_lock.release()
        copied = self.manager.load(copied['id'])
        for cell in copied['cells']:
            self.assertEqual(cell_graph(copied, cell)['1']['inputs']['prompt'], self.value['prompt'])

    def test_extend_appends_selected_columns_and_only_submits_their_frozen_graphs(self):
        self.value.update(steps=31, cfg=3.5)
        data = self.create()
        identity = data['id']
        self.manager.freeze(data)
        for cell in data['cells']:
            name = cell['id'] + '.png'
            Image.new('RGB', (32, 32), 'red').save(self.manager.directory(identity) / 'images' / name)
            cell.update(status='complete', images=[name])
        self.manager.save({**data, 'status': 'complete'})
        self.continue_run()
        for original in self.value['checkpoints']:
            (self.run / original).unlink()
        options = self.manager.extension_options(identity)['checkpoints']
        self.assertEqual([c['label'] for c in options], ['Step 125', 'Step 150'])
        chosen = options[1]['path']
        graphs = []
        def remote(url, payload=None, **kwargs):
            if url.endswith('/begin'): return {'token': 'lease', 'active': True}
            if url.endswith('/register'): return {'checkpoint_id': 'new'}
            if url.endswith('/prompt'):
                graphs.append(payload['prompt'])
                return {'prompt_id': str(len(graphs))}
            if url.endswith('/end'): return {}
            self.fail('Unexpected comparison request')
        def finish(manifest, cell):
            cell.update(status='complete')
        with patch.object(self.manager, 'launch') as launch:
            extended = self.manager.extend(identity, [chosen, chosen])
        first = len(data['columns'])
        launch.assert_called_once_with(identity, prepare=True, first_column=first)
        with patch('studio.comparisons.request', side_effect=remote), patch.object(self.manager, 'wait_cell', side_effect=finish):
            self.manager.worker(identity, True, first_column=first)
        saved = self.manager.load(identity)
        self.assertEqual(saved['status'], 'complete')
        self.assertEqual(extended['id'], identity)
        self.assertEqual(saved['columns'][:first], data['columns'])
        self.assertEqual(saved['columns'][first]['path'], chosen)
        self.assertEqual(saved['cells'][:len(data['cells'])], data['cells'])
        self.assertEqual(graphs, [cell_graph(data, {'seed': s}, 'new') for s in self.value['seeds']])
        self.assertEqual(self.manager.extension_options(identity)['checkpoints'], options[:1])
        with Image.open(self.manager.composite(identity)) as grid:
            self.assertEqual(grid.width, 100 + 256 * (first + 1))
        with self.assertRaises(ValueError):
            self.manager.extend(identity, [chosen])
        # A later extension of a stopped grid leaves its unfinished old tiles alone.
        saved['cells'][0].update(status='pending', images=[])
        self.manager.save({**saved, 'status': 'stopped'})
        with patch.object(self.manager, 'launch'):
            self.manager.extend(identity, [options[0]['path']])
        graphs.clear()
        with patch('studio.comparisons.request', side_effect=remote), patch.object(self.manager, 'wait_cell', side_effect=finish):
            self.manager.worker(identity, True, first_column=len(saved['columns']))
        later = self.manager.load(identity)
        self.assertEqual(len(graphs), len(self.value['seeds']))
        self.assertEqual(later['cells'][:len(saved['cells'])], saved['cells'])
        self.assertEqual(later['status'], 'stopped')
        self.assertEqual(self.manager.extension_options(identity)['checkpoints'], [])

    def test_extension_revalidates_current_inventory_and_capacity_before_mutating(self):
        data = self.create()
        identity = data['id']
        folder = self.continue_run()
        self.manager.save({**data, 'status': 'stopped'})
        candidates = self.manager.extension_options(identity)['checkpoints']
        chosen = candidates[0]['path']
        (self.run / candidates[1]['path']).unlink()
        before = self.manager.load(identity)
        for selection in ([], 'invalid', [chosen, candidates[1]['path']], [data['columns'][1]['path']],
                          [(folder / 'checkpoint_000000100.safetensors').relative_to(self.run).as_posix()]):
            with self.assertRaises(ValueError):
                self.manager.extend(identity, selection)
        with patch('studio.comparisons.MAX_CELLS', len(data['cells'])+1), self.assertRaisesRegex(ValueError, 'at most'):
            self.manager.extend(identity, [chosen])
        self.assertEqual(self.manager.load(identity), before)
        self.assertFalse(self.service.job_lock.locked())
        self.manager.save({**before, 'created': time.time()+60})
        self.assertEqual(self.manager.extension_options(identity)['checkpoints'], [])
        self.manager.save({**before, 'status': 'running'})
        with self.assertRaises(Conflict):
            self.manager.extend(identity, [chosen])
        self.manager.save({**before, 'kind': 'training_preview'})
        with self.assertRaises(ValueError):
            self.manager.extend(identity, [chosen])

    def test_filter_requires_create_matching_family_and_connected_targets(self):
        self.assertIsNotNone(supported_profile(profile(), 'krea2'))
        self.assertIsNone(supported_profile(profile(), 'qwen21'))
        for change in ('edit', 'orphan', 'stale', 'reference', 'seed'):
            p = profile()
            if change == 'edit': p['kind'] = 'edit'
            if change == 'orphan': p['snapshot']['output']['4']['inputs']['model'] = ['2', 0]
            if change == 'stale': p['stale'] = True
            if change == 'reference': p['snapshot']['output']['1']['class_type'] = 'LoadImage'
            if change == 'seed': p['snapshot']['output']['4']['inputs']['seed'] = ['10', 0]
            self.assertIsNone(supported_profile(p, 'krea2'), change)

    def test_frozen_graph_keeps_support_loras_and_exact_prompt_seed(self):
        data = self.create()
        before = copy.deepcopy(data['profile'])
        for cell in data['cells']:
            graph = cell_graph(data, cell, None if cell['column'] == 0 else 'registered')
            self.assertEqual(graph['1']['class_type'], 'KCPP_PromptSlot')
            self.assertEqual(graph['1']['inputs']['prompt'], self.value['prompt'])
            self.assertEqual(graph['4']['inputs']['seed'], cell['seed'])
            self.assertEqual(graph['3']['inputs']['lora_stack_json'], before['snapshot']['output']['3']['inputs']['lora_stack_json'])
            target = graph['4']['inputs']['model'][0]
            if cell['column']:
                self.assertEqual(graph[target]['inputs']['checkpoint_id'], 'registered')
                self.assertEqual(graph[target]['inputs']['model'], ['3', 0])
                self.assertEqual(graph[target]['inputs']['strength'], 0.75)
            else:
                self.assertEqual(target, '3')
        self.assertEqual(data['profile'], before)

    def test_snapshots_survive_source_retention_and_capabilities_are_one_use(self):
        data = self.create()
        self.manager.freeze(data)
        self.output.joinpath('lora_results-run_25.safetensors').unlink()
        frozen = self.manager.load(data['id'])
        digest = frozen['columns'][1]['digest']
        token = self.manager.grant(data['id'], digest)
        capability = self.manager.capability(token)
        self.assertTrue(Path(capability['path']).is_file())
        self.assertTrue(Path(capability['path']).is_relative_to(self.service.store.root))
        with self.assertRaises(KeyError): self.manager.capability(token)
        self.manager.freeze(frozen)  # Reuses frozen files, never needs deleted training output.
        with self.assertRaises(ValueError): self.manager.directory('../escape')
        with self.assertRaises(KeyError): self.manager.image(data['id'], '../../studio.sqlite3')

    def test_delete_removes_comparison_files_and_preserves_run_and_other_comparisons(self):
        data, other = self.create(), self.create()
        identity = data['id']
        self.manager.freeze(data)
        root = self.manager.directory(identity)
        (root / 'images' / 'cell.png').write_bytes(b'synthetic image')
        (root / 'grid.png').write_bytes(b'synthetic grid')
        token = self.manager.grant(identity, data['columns'][1]['digest'])
        self.manager.save({**data, 'status': 'complete'})
        self.assertTrue(self.manager.delete(identity)['deleted'])
        self.assertFalse(root.exists())
        self.assertEqual([c['id'] for c in self.manager.list(self.job['id'])], [other['id']])
        self.assertTrue(all((self.run / path).is_file() for path in self.value['checkpoints']))
        with self.assertRaises(KeyError): self.manager.capability(token)

    def test_delete_guards_and_retry_after_file_lock(self):
        data = self.create()
        identity = data['id']
        with self.assertRaises(Conflict): self.manager.delete(identity)
        self.manager.save({**data, 'status': 'complete', 'kind': 'training_preview'})
        with self.assertRaises(ValueError): self.manager.delete(identity)
        self.manager.save({**data, 'status': 'stopped'})
        self.manager.active.add(identity)
        with self.assertRaises(Conflict): self.manager.delete(identity)
        self.manager.active.clear()
        with patch('studio.comparisons.shutil.rmtree', side_effect=PermissionError):
            with self.assertRaisesRegex(Conflict, 'retry Delete comparison'): self.manager.delete(identity)
        self.assertEqual(self.manager.load(identity)['status'], 'deleting')
        with self.assertRaises(Conflict): self.manager.action(identity, 'rerun')
        self.assertTrue(self.manager.delete(identity)['deleted'])

    def test_interrupted_submission_can_be_deleted_once_queue_is_idle(self):
        data = self.create()
        data['cells'][0]['status'] = 'submitting'
        self.manager.save({**data, 'status': 'interrupted'})
        with patch('studio.comparisons.request', side_effect=[{'queue_running': [1]}, {}]):
            with self.assertRaises(Conflict): self.manager.delete(data['id'])
        with patch('studio.comparisons.request', side_effect=[{}, {}]):
            self.assertTrue(self.manager.delete(data['id'])['deleted'])

    def test_native_size_selection_clears_overrides_and_survives_reload(self):
        p = profile()
        p['snapshot']['output']['4']['inputs'].update(width=['1', 2], height=['1', 3])
        p['snapshot']['output']['1']['inputs'].update(resolution_width=512, resolution_height=768)
        self.catalog['workflows'] = [supported_profile(p, 'krea2')]
        self.value.update(aspect_ratio='16:9 (Widescreen)', megapixels=1.5)
        data = self.create()
        self.assertEqual(data['settings']['multiple'], 32)
        before = copy.deepcopy(data['profile'])
        for cell in data['cells']:
            inputs = cell_graph(data, cell)['1']['inputs']
            self.assertEqual((inputs['aspect_ratio'], inputs['megapixels'], inputs['multiple']),
                             ('16:9 (Widescreen)', 1.5, 32))
            self.assertEqual((inputs['resolution_width'], inputs['resolution_height']), (0, 0))
        self.assertEqual(data['profile'], before)
        # Non-32 multiples are accepted and passed to the native prompt node.
        self.value.update(multiple=12)
        data = self.create()
        self.assertEqual(cell_graph(data, data['cells'][0])['1']['inputs']['multiple'], 12)

    def test_size_validation_rejects_invalid_or_fixed_workflow_overrides(self):
        valid = dict(aspect_ratio='1:1 (Square)', megapixels=1, multiple=32)
        with patch.object(self.manager, 'catalog', return_value=self.catalog):
            with self.assertRaisesRegex(ValueError, 'does not expose resolution'):
                self.manager.start(self.job['id'], {**self.value, **valid})
        p = profile()
        p['snapshot']['output']['4']['inputs'].update(width=['1', 2], height=['1', 3])
        self.catalog['workflows'] = [supported_profile(p, 'krea2')]
        for change in [dict(aspect_ratio='4:5'), dict(aspect_ratio=[]), dict(megapixels=True),
                       dict(megapixels=float('nan')), dict(megapixels=0), dict(megapixels=17),
                       dict(multiple=True), dict(multiple=32.0), dict(multiple=10),
                       dict(multiple=0), dict(multiple=132), dict(width=512, height=512)]:
            with self.subTest(change=change), patch.object(self.manager, 'catalog', return_value=self.catalog):
                with self.assertRaises(ValueError):
                    self.manager.start(self.job['id'], {**self.value, **valid, **change})
                self.assertFalse(self.service.job_lock.locked())

    def test_legacy_dimensions_and_workflow_defaults_stay_exact(self):
        p = profile()
        p['snapshot']['output']['4']['inputs'].update(width=['1', 2], height=['1', 3])
        p['snapshot']['output']['1']['inputs'].update(aspect_ratio='3:2 (Photo)', megapixels=2,
                                                     multiple=64, resolution_width=768, resolution_height=512)
        self.catalog['workflows'] = [supported_profile(p, 'krea2')]
        data = self.create()
        inputs = cell_graph(data, data['cells'][0])['1']['inputs']
        self.assertEqual((inputs['resolution_width'], inputs['resolution_height']), (768, 512))
        self.value.update(width=1024, height=1536)
        data = self.create()
        inputs = cell_graph(data, data['cells'][0])['1']['inputs']
        self.assertEqual((inputs['resolution_width'], inputs['resolution_height']), (1024, 1536))

    def test_validation_and_training_exclusion_release_reservation(self):
        for key, val in [('prompts', []), ('prompts', ['a', ' ']), ('prompts', 'invalid'), ('prompts', ['x']*4),
                         ('seeds', [-1]), ('seeds', [True]), ('strength', float('nan')),
                         ('checkpoints', ['../outside.safetensors']), ('width', 513), ('seeds', list(range(129)))]:
            with self.subTest(key=key, val=val), patch.object(self.manager, 'catalog', return_value=self.catalog):
                invalid = {**self.value, key: val}
                with self.assertRaises(ValueError): self.manager.start(self.job['id'], invalid)
                self.assertFalse(self.service.job_lock.locked())
        self.job['status'] = 'running'
        self.service.store.put_item('jobs', self.job)
        with self.assertRaises(Conflict): self.manager.reserve()

    def test_worker_order_persistence_failure_and_offline_export(self):
        data = self.create()
        submitted = []
        reservations = []
        def remote(url, payload=None, **kwargs):
            if url.endswith('/register'): return {'checkpoint_id': 'registered'}
            if '/generation/' in url:
                reservations.append(url.rsplit('/', 1)[1])
                return {'token': 'reservation', 'active': True}
            if url.endswith('/prompt'):
                self.assertEqual(kwargs['headers'], {'X-LoRA-Studio-Reservation': 'reservation'})
                submitted.append(payload['prompt']['4']['inputs']['seed'])
                return {'prompt_id': str(len(submitted))}
            self.fail('Unexpected request')
        def completed(manifest, cell):
            if cell['seed'] == 123 and cell['column'] == 1:
                raise ValueError('Synthetic failure')
            name = cell['id'] + '-0.png'
            Image.new('RGB', (64, 32), 'blue').save(self.manager.directory(data['id'])/'images'/name)
            cell.update(status='complete', images=[name])
        self.service.job_lock.acquire()
        with patch('studio.comparisons.request', side_effect=remote), patch.object(self.manager, 'wait_cell', side_effect=completed):
            self.manager.worker(data['id'], True)
        saved = self.manager.load(data['id'])
        self.assertEqual(submitted, [42, 123, 42, 123, 42, 123])
        self.assertEqual(reservations, ['begin', 'end'])
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(sum(c['status'] == 'complete' for c in saved['cells']), 5)
        self.assertFalse(self.service.job_lock.locked())
        with Image.open(self.manager.composite(data['id'])) as img:
            self.assertEqual(img.size, (868, 660))
        reopened = Comparisons(self.service, 'http://127.0.0.1:8787')
        self.assertEqual(reopened.list(self.job['id'])[0]['cells'], saved['cells'])

    def test_lost_submit_response_is_not_blindly_retried(self):
        data = self.create()
        data['cells'][0]['status'] = 'submitting'
        self.manager.save(data)
        reopened = Comparisons(self.service, 'http://127.0.0.1:8787')
        self.assertEqual(reopened.load(data['id'])['status'], 'interrupted')
        with self.assertRaises(Conflict): reopened.action(data['id'], 'retry')

    def test_reservation_loss_leaves_cell_retryable_and_releases_local_lock(self):
        data = self.create()
        calls = []
        def remote(url, payload=None, **kwargs):
            calls.append(url.rsplit('/', 1)[1])
            if url.endswith('/begin'): return {'token': 'lease', 'active': True}
            if url.endswith('/end'): return {}
            if url.endswith('/prompt'): raise IntegrationHTTPError(409, 'Expired lease')
            self.fail('Unexpected request')
        self.service.job_lock.acquire()
        with patch('studio.comparisons.request', side_effect=remote):
            self.manager.worker(data['id'], True)
        saved = self.manager.load(data['id'])
        self.assertEqual(saved['status'], 'interrupted')
        self.assertEqual(saved['cells'][0]['status'], 'pending')
        self.assertEqual(calls, ['begin', 'prompt', 'end'])
        self.assertFalse(self.service.job_lock.locked())

    def test_stopping_while_waiting_ends_reservation_without_submitting(self):
        data = self.create()
        calls = []
        def remote(url, payload=None, **kwargs):
            action = url.rsplit('/', 1)[1]
            calls.append(action)
            if action == 'begin':
                saved = self.manager.load(data['id'])
                saved['status'] = 'stopping'
                self.manager.save(saved)
                return {'token': 'lease', 'active': False}
            if action == 'end': return {}
            self.fail('Unexpected request')
        self.service.job_lock.acquire()
        with patch('studio.comparisons.request', side_effect=remote):
            self.manager.worker(data['id'], True)
        self.assertEqual(self.manager.load(data['id'])['status'], 'stopped')
        self.assertEqual(calls, ['begin', 'end'])
        self.assertFalse(self.service.job_lock.locked())

    def test_rerun_uses_retained_snapshots_after_sources_are_deleted(self):
        data = self.create()
        self.manager.freeze(data)
        for path in self.output.glob('*.safetensors'):
            path.unlink()
        with patch.object(self.manager, 'launch'):
            copied = self.manager.action(data['id'], 'rerun')
        self.service.job_lock.release()
        repeated = self.manager.load(copied['id'])
        self.manager.save({**data, 'status': 'complete'})
        with self.assertRaisesRegex(Conflict, 're-run'): self.manager.delete(data['id'])
        self.manager.freeze(repeated)
        self.assertTrue(self.manager.delete(data['id'])['deleted'])
        self.assertEqual(repeated['settings'], data['settings'])
        self.assertNotEqual(repeated['id'], data['id'])
        self.assertTrue(all(c['status'] == 'pending' for c in repeated['cells']))
        self.assertTrue(all((self.manager.directory(repeated['id'])/'weights'/(c['digest']+'.safetensors')).is_file()
                            for c in repeated['columns'] if not c.get('baseline')))


class BridgeCase(unittest.TestCase):
    def test_http_capability_registers_only_frozen_file_and_detects_replacement(self):
        from server import make_server
        path = Path(__file__).resolve().parents[1]/'integrations/promptstudio/lora_studio_bridge.py'
        spec = importlib.util.spec_from_file_location('synthetic_bridge_http', path)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            server = make_server(0, temporary)
            job, run, output = fixture(server.service.store)
            weights(output/'lora_results-run.safetensors', 100)
            manager = server.service.comparisons
            config = {'workflow': profile()['id'], 'checkpoints': ['output/lora_results-run/lora_results-run.safetensors'],
                      'prompt': 'Synthetic shape', 'seeds': [42]}
            with patch.object(manager, 'catalog', return_value={'workflows':[supported_profile(profile(), 'krea2')]}), patch.object(manager, 'launch'):
                data = manager.start(job['id'], config)
            server.service.job_lock.release()
            frozen = manager.load(data['id'])
            manager.freeze(frozen)
            digest = frozen['columns'][0]['digest']
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                identity = bridge.register_checkpoint(manager.origin, manager.grant(data['id'], digest))
                self.assertEqual(bridge.LoraStudioCheckpoint().load('synthetic-model', identity, 0), ('synthetic-model',))
                self.assertTrue(bridge.REGISTRY[identity]['path'].is_relative_to(Path(temporary).resolve()))
                with self.assertRaises(ValueError): bridge.register_checkpoint(manager.origin, str(bridge.REGISTRY[identity]['path']))
                with bridge.REGISTRY[identity]['path'].open('ab') as stream: stream.write(b'changed')
                with self.assertRaises(ValueError): bridge.LoraStudioCheckpoint().load('synthetic-model', identity, 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_only_managed_capabilities_no_direct_paths_or_remote_origins(self):
        path = Path(__file__).resolve().parents[1]/'integrations/promptstudio/lora_studio_bridge.py'
        spec = importlib.util.spec_from_file_location('synthetic_bridge', path)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        for origin, token in [('https://example.com', 'a'*64), ('http://localhost:1/other', 'a'*64),
                              ('http://127.0.0.1:1', '../weights')]:
            with self.assertRaises(ValueError): bridge.register_checkpoint(origin, token)
        with self.assertRaises(ValueError): bridge.LoraStudioCheckpoint().load(object(), 'unregistered', 1)


if __name__ == '__main__':
    unittest.main()

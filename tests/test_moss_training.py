import json
from pathlib import Path
import sys
import tempfile
import unittest

from studio.captioners import raw_caption_instruction
from studio.caption_processing import processing_instruction
from studio.comparisons import supported_profile
from studio.domain import catalog, caption_instruction, normalize_project
from studio.preparation import bucket, PROFILES
from studio.presets import from_run
from studio.store import Store
from studio.trainer import backend_status, config_for
from tests.test_comparisons import profile


ROOT = Path(__file__).resolve().parents[1] / 'internal-tests/artifacts/unit'
ROOT.mkdir(parents=True, exist_ok=True)


class MossTrainingCase(unittest.TestCase):
    def project(self, model='moss_base', **training):
        return normalize_project({'model': model, 'trigger': 'synthetic',
                                  'sample_prompts': 'synthetic object on a table', 'training': training})

    def config(self, project):
        return config_for(project, 'synthetic-dataset', 'synthetic-output', 'test')

    def test_base_and_sft_export_distinct_weights_and_moss_contract(self):
        for model, repo in [('moss_base', 'Base'), ('moss_sft', 'SFT')]:
            with self.subTest(model=model):
                p = self.project(model)
                cfg = self.config(p)
                process = cfg['config']['process'][0]
                m, train = process['model'], process['train']
                self.assertEqual(m['arch'], 'moss_image')
                self.assertEqual(m['name_or_path'], 'OpenMOSS-Team/MOSS-Image-' + repo)
                self.assertEqual((m['qtype'], m['qtype_te']), ('convrot8', 'convrot8'))
                self.assertTrue(m['quantize'] and m['quantize_te'] and m['low_vram'])
                self.assertEqual(m['model_kwargs'], {'uncond_skip_layers': [22], 'sample_shift': 5.0})
                self.assertEqual(process['network']['network_kwargs']['ignore_if_contains'], ['layers.22.'])
                self.assertFalse(train['train_text_encoder'])
                self.assertTrue(train['cache_text_embeddings'] and train['gradient_checkpointing'])
                self.assertEqual((train['noise_scheduler'], train['timestep_type']), ('flowmatch', 'shift'))
                self.assertEqual((train['batch_size'], train['lr'], train['optimizer']), (1, 1e-4, 'adamw8bit'))
                self.assertEqual((process['sample']['guidance_scale'], process['sample']['sample_steps']), (3, 50))
                self.assertEqual(process['datasets'][0]['resolution'], [1024])
                self.assertFalse(process['datasets'][0]['shuffle_tokens'])
                self.assertNotIn('edit', m['model_kwargs'])
                public = json.loads(cfg['meta']['lora_studio'])['training']
                self.assertEqual(public['model']['uncond_skip_layers'], [22])
                self.assertEqual(public['network']['network_kwargs']['ignore_if_contains'], ['layers.22.'])

    def test_overrides_survive_model_changes_and_preset_roundtrip(self):
        p = self.project(moss_precision='bf16', moss_low_vram=False, moss_timestep_type='sigmoid',
                         optimizer='automagic3', steps=750, rank=32, sample_steps=60)
        other = normalize_project({**p, 'model': 'krea2'})
        restored = normalize_project({**other, 'model': 'moss_base'})
        self.assertEqual(p['training'], restored['training'])
        cfg = self.config(restored)
        process = cfg['config']['process'][0]
        self.assertFalse(process['model']['quantize'] or process['model']['quantize_te'] or process['model']['low_vram'])
        self.assertEqual(process['train']['timestep_type'], 'sigmoid')
        self.assertEqual(process['train']['steps'], 750)
        preset = from_run('Synthetic MOSS', cfg, {'project': p, 'run_id': 'test', 'backend_commit': 'synthetic'})
        self.assertEqual(preset['training']['moss_precision'], 'bf16')
        self.assertEqual(preset['training']['sample_steps'], 60)
        self.assertNotIn('synthetic object', json.dumps(preset))
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            store = Store(folder)
            saved = store.save_project(p)
            self.assertEqual(store.project(saved['id'])['training'], p['training'])

    def test_automagic_does_not_override_moss_shift_default(self):
        process = self.config(self.project(optimizer='automagic3'))['config']['process'][0]
        self.assertEqual(process['train']['timestep_type'], 'shift')
        self.assertEqual(process['train']['optimizer'], 'automagic3')

    def test_invalid_options_and_resolution_are_rejected(self):
        for settings in [{'moss_precision': 'nvfp4'}, {'moss_low_vram': 'false'},
                         {'moss_timestep_type': 'invalid'}, {'moss_precision': []},
                         {'moss_timestep_type': {}}, {'resolution': 1000}]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.project(**settings)
        with self.assertRaises(ValueError):
            self.project('moss_edit')

    def test_catalog_geometry_and_caption_paths(self):
        models = {m['id']: m for m in catalog()['models']}
        for model in ('moss_base', 'moss_sft'):
            self.assertEqual(models[model]['training_defaults']['sample_steps'], 50)
            self.assertEqual(PROFILES[model]['multiple'], 16)
            w, h = bucket(3000, 2000, 1024, 16)
            self.assertEqual((w % 16, h % 16), (0, 0))
            for kind in ('character', 'object', 'style', 'concept'):
                p = normalize_project({**self.project(model), 'kind': kind})
                self.assertIn('MOSS Image', caption_instruction(p))
                self.assertIn('MOSS Image', raw_caption_instruction(p))
                self.assertIn('MOSS Image', processing_instruction(p, 'A blue object sits on a table.'))

    def test_support_is_gated_by_installed_adapter(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            root = Path(folder)
            (root / 'run.py').write_text('# synthetic backend', encoding='utf-8')
            settings = {'toolkit_path': str(root), 'toolkit_python': sys.executable}
            self.assertFalse(backend_status(settings)['models']['moss_base'])
            adapter = root / 'extensions_built_in/diffusion_models/moss_image/moss_image.py'
            adapter.parent.mkdir(parents=True)
            adapter.write_text('arch = "moss_image"', encoding='utf-8')
            self.assertTrue(backend_status(settings)['models']['moss_base'])
            self.assertTrue(backend_status(settings)['models']['moss_sft'])

    def test_promptstudio_moss_family_and_existing_filters(self):
        p = profile()
        p['loraNodes'][0]['loraType'] = 'MOSS-SFT'
        for model in ('moss_base', 'moss_sft'):
            self.assertIsNotNone(supported_profile(p, model))
        self.assertIsNone(supported_profile(p, 'krea2'))
        p['kind'] = 'edit'
        self.assertIsNone(supported_profile(p, 'moss_base'))

    def test_existing_models_keep_defaults_and_quantization(self):
        for model in ('krea2', 'qwen21', 'flux', 'sdxl'):
            p = self.project(model)
            process = self.config(p)['config']['process'][0]
            self.assertEqual(process['model']['qtype'], 'qfloat8')
            self.assertNotIn('network_kwargs', process['network'])
            self.assertEqual(p['training']['sample_steps'], 40 if model == 'qwen21' else 30)

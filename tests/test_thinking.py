"""Synthetic Thinking profile and request contracts; no live services."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import llm
from studio.integrations import PromptStudio
from studio.service import Service


PROFILE = {**llm.template.LLAMACPP_LLM_PROFILE_DEFAULTS,
           'thinking_mode': 'High', 'thinking_modes': ['Low', 'High'],
           'instruct_modes': ['Disabled', 'Low'], 'thinking_temperature': .42, 'temperature': .12}


class ThinkingCase(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'internal-tests/artifacts/unit'
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / 'data')
        self.addCleanup(lambda: llm._BACKENDS.pop(self.service.settings()['_llm_root'], None))

    def remote(self, selected='synthetic.json', profile=None):
        return patch('studio.integrations.request', side_effect=[
            {'activeChatId': 'synthetic'},
            {'chats': [{'studioSettings': {'llm_provider': 'llamacpp',
                'llamacpp_config_profile': 'synthetic.json', 'thinking_mode': 'Low'}}]},
            {'selected_profile': selected, 'llm_profile': profile or copy.deepcopy(PROFILE)}])

    def test_discovery_does_not_save_draft_or_change_promptstudio(self):
        before = self.service.settings()
        with self.remote() as request:
            result = self.service.llm_thinking_options({'llm_thinking_mode': 'Instruct Low'})
        self.assertEqual(result['modes'], ['Low', 'High', 'Disabled', 'Instruct Low'])
        self.assertEqual(result['default'], 'High')
        self.assertEqual(request.call_args.args[1]['action'], 'list')
        self.assertEqual(self.service.settings(), before)

    def test_promptstudio_mode_reaches_image_and_text_requests(self):
        for mode in ('High', 'Disabled', 'Instruct Low', ''):
            with self.subTest(mode=mode):
                bridge = PromptStudio('http://localhost:8188', mode)
                with self.remote():
                    connection = bridge.connection()
                with patch.object(bridge, 'upload', return_value={'name': 'synthetic'}), \
                     patch('studio.integrations.request', return_value={'message': 'synthetic'}) as request:
                    bridge.caption('Synthetic question', b'image', 'synthetic.png', connection)
                    bridge.text('Synthetic question', connection)
                for call in request.call_args_list:
                    self.assertEqual(call.args[1]['thinking_mode'], mode or 'High')

    def test_changed_profile_rejects_stale_override_and_missing_profile(self):
        with self.remote(), self.assertRaisesRegex(ValueError, 'saved Thinking mode'):
            PromptStudio('http://localhost:8188', 'Spoon').connection()
        with self.remote(selected='other.json'), self.assertRaisesRegex(ValueError, 'profile is missing'):
            PromptStudio('http://localhost:8188', '').connection()

    def test_other_provider_only_offers_exposed_saved_mode(self):
        bridge = PromptStudio('http://localhost:8188', '')
        with patch('studio.integrations.request', return_value={'chats': [{'studioSettings': {
                'llm_provider': 'ollama', 'thinking_mode': 'Low',
                'llamacpp_generation_settings': PROFILE}}]}):
            connection = bridge.connection({'activeChatId': 'synthetic'})
        self.assertEqual(connection['thinking_mode'], 'Low')
        self.assertEqual(llm.thinking_options(bridge.thinking_profile)['modes'], ['Low'])

    def test_override_persists_and_standalone_uses_matching_sampler(self):
        saved = self.service.save_settings({'integration': 'standalone', 'llm_provider': 'ollama',
            'ollama_model': 'synthetic', 'llm_profiles': {'ollama': PROFILE}, 'llm_thinking_mode': 'Instruct Low'})
        backend = llm.backend(saved)
        for mode, temperature in [('Instruct Low', .12), ('High', .42)]:
            settings = self.service.save_settings({'llm_thinking_mode': mode})
            with patch.object(llm.native, '_generate_ollama', return_value='synthetic') as generate:
                backend.generate(settings, 'Synthetic question', None, None, temperature=.1, max_tokens=50)
            self.assertEqual(generate.call_args.kwargs['thinking_mode'], mode)
            self.assertEqual(generate.call_args.kwargs['temperature'], temperature)
        restored = Service(self.service.store.root).settings()
        self.assertEqual(restored['llm_thinking_mode'], 'High')
        self.assertEqual(restored['llm_profiles']['ollama']['thinking_mode'], 'High')
        with self.assertRaisesRegex(ValueError, 'supported Thinking'):
            self.service.save_settings({'llm_thinking_mode': 'unsupported'})

    def test_standalone_config_override_selects_instruct_sampler(self):
        settings = self.service.save_settings({'integration': 'standalone'})
        backend = llm.backend(settings)
        model = Path(self.temp.name) / 'synthetic.gguf'
        model.touch()
        backend.profile({'action': 'save', 'llamacpp_config_profile': 'synthetic.json',
                         'config': {'model_gguf': str(model), 'llm_profile': PROFILE}})
        settings = self.service.save_settings({'llamacpp_config_profile': 'synthetic.json',
                                              'llm_thinking_mode': 'Instruct Low'})
        self.assertEqual(self.service.llm_thinking_options({})['modes'], ['Low', 'High', 'Disabled', 'Instruct Low'])
        with patch.object(llm.native, '_generate_llamacpp', return_value='synthetic') as generate:
            backend.generate(settings, 'Synthetic question', None, None, temperature=.1, max_tokens=50)
        self.assertEqual(generate.call_args.kwargs['thinking_mode'], 'Instruct Low')
        self.assertEqual(generate.call_args.kwargs['temperature'], .12)

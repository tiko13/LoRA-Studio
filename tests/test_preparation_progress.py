"""Synthetic preparation streams and session-cache lifecycle; no real inference."""
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest.mock import patch

from studio import llm
from studio.integrations import standalone_caption, PromptStudio
from studio.preparation_progress import PreparationProgress, stage, begin_request, finish_response, update_images
from studio.service import Service
from tests.fixtures import fixture


class PreparationProgressCase(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'internal-tests/artifacts/unit'
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.progress = PreparationProgress(self.root)
        self.images = [{'id': 'one', 'name': 'synthetic.png', 'included': True, 'plan': {'digest': 'synthetic'}},
                       {'id': 'two', 'name': 'second.png', 'included': True}]

    def test_all_images_attempts_and_complete_streams_retained_until_restart(self):
        with self.progress.track('job', self.images):
            stage('Reading image', self.images[0])
            receive = begin_request()
            receive({'reasoning_content': 'synthetic ' * 3000})
            receive({'reasoning': 'end', 'content': 'partial'})
            finish_response('complete response')
            begin_request()({'reasoning_content': 'second attempt'})
            finish_response('second response')
            update_images([{'id': 'one', 'caption': 'synthetic caption'}])
            stage('Preparing caption text', self.images[1])
            self.assertEqual(self.progress.snapshot('job')['current'], 1)
        cached = self.progress.snapshot('job')
        self.assertIsNone(cached['current'])
        self.assertEqual(len(cached['images']), 2)
        self.assertEqual(cached['images'][0]['plan']['digest'], 'synthetic')
        self.assertEqual(cached['images'][0]['caption'], 'synthetic caption')
        requests = cached['stages'][0]['requests']
        self.assertEqual(requests[0]['reasoning'], 'synthetic ' * 3000 + 'end')
        self.assertEqual(requests[0]['response'], 'complete response')
        self.assertEqual(requests[1]['reasoning'], 'second attempt')
        self.assertEqual(PreparationProgress(self.root, purge=False).snapshot('job'), cached)
        original = self.root / 'original.png'
        original.write_bytes(b'synthetic original')
        self.assertIsNone(PreparationProgress(self.root).snapshot('job'))
        self.assertEqual(original.read_bytes(), b'synthetic original')

    def test_failed_request_keeps_partial_stream_and_context_does_not_leak(self):
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            with self.progress.track('job', self.images):
                stage('Reading', self.images[0])
                begin_request()({'reasoning_content': 'partial thinking'})
                raise RuntimeError('synthetic failure')
        self.assertEqual(self.progress.snapshot('job')['stages'][0]['requests'][0]['reasoning'], 'partial thinking')
        self.assertIsNone(begin_request())
        with self.assertRaises(ValueError):
            self.progress.snapshot('../escape')

    def test_actual_sse_transport_delivers_tokens_before_completion(self):
        class Response:
            def __iter__(inner):
                yield b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}\n'
                self.assertEqual(self.progress.snapshot('job')['stages'][0]['requests'][0]['reasoning'], 'thinking')
                yield b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n'
                yield b'data: [DONE]\n'
            def close(inner):
                pass
        with self.progress.track('job', self.images):
            stage('Reading', self.images[0])
            with patch.object(llm.native, '_open_provider_response', return_value=Response()):
                result = llm.native._post_llamacpp_chat('http://127.0.0.1:8080', {}, 10, delta_hook=begin_request())
            self.assertEqual(result['choices'][0]['message']['content'], 'answer')

    def test_standalone_and_bridge_capture_completed_nonstream_response(self):
        with self.progress.track('job', self.images):
            stage('Caption', self.images[0])
            with patch('studio.integrations.request', return_value={'choices': [{'message': {'content': 'synthetic answer'}}]}):
                standalone_caption({'llm_provider': 'openai', 'llm_url': 'http://localhost:8080/v1', 'llm_model': 'synthetic'}, 'question', None, None)
            bridge = PromptStudio('http://localhost:8188')
            with patch('studio.integrations.request', return_value={'message': 'bridge answer'}):
                bridge.text('synthetic question', {})
            requests = self.progress.snapshot('job')['stages'][0]['requests']
            self.assertEqual([r['response'] for r in requests], ['synthetic answer', 'bridge answer'])
            self.assertTrue(all(not r['reasoning'] for r in requests))

    def test_backend_callback_and_job_cache_do_not_persist_streams_in_database(self):
        service = Service(self.root / 'service')
        project = service.store.save_project({'description': 'Synthetic shape', 'trigger': 'shape', 'kind': 'character'})
        image = service.import_image(project['id'], {'name': 'synthetic.png', 'data': base64.b64encode(fixture()).decode()})['image']
        settings = service.save_settings({'integration': 'standalone', 'llm_provider': 'llamacpp', 'llamacpp_model': 'synthetic'})
        self.addCleanup(lambda: llm._BACKENDS.pop(settings['_llm_root'], None))
        ready, release = threading.Event(), threading.Event()
        def generate(**kwargs):
            kwargs['delta_hook']({'reasoning_content': 'synthetic reasoning'})
            ready.set()
            release.wait(3)
            return 'synthetic final'
        def work(job, stop):
            stage('Reading image', image)
            standalone_caption(settings, 'question', None, None)
        with patch.object(llm.native, '_generate_llamacpp', side_effect=generate):
            job = service.new_job(project['id'], 'caption', work)
            try:
                self.assertTrue(ready.wait(3))
                self.assertEqual(service.preparation_progress.snapshot(job['id'])['stages'][-1]['requests'][0]['reasoning'], 'synthetic reasoning')
            finally:
                release.set()
            for _ in range(300):
                saved = service.store.item('jobs', job['id'])
                if saved['status'] not in {'queued', 'running'}:
                    break
                time.sleep(.01)
        self.assertEqual(saved['status'], 'complete', saved.get('error'))
        self.assertNotIn('synthetic reasoning', json.dumps(saved))
        cached = service.preparation_progress.snapshot(job['id'])
        self.assertEqual(cached['images'][0]['id'], image['id'])
        self.assertEqual(cached['stages'][-1]['requests'][0]['response'], 'synthetic final')

    def test_http_details_include_cache_but_activity_does_not(self):
        from server import make_server
        server = make_server(0, self.root / 'http')
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            service = server.service
            project = service.store.save_project({'description': 'Synthetic shape', 'trigger': 'shape'})
            job = {'id': 'synthetic-job', 'project': project['id'], 'status': 'complete', 'kind': 'caption', 'created': 1, 'messages': []}
            service.store.put_item('jobs', job)
            with service.preparation_progress.track(job['id'], self.images):
                stage('Reading', self.images[0])
                begin_request()({'reasoning_content': 'synthetic private stream'})
                finish_response('synthetic answer')
            base = f'http://127.0.0.1:{server.server_port}/api'
            for path in ('/jobs/synthetic-job', '/jobs/synthetic-job/preparation'):
                with urllib.request.urlopen(base + path) as response:
                    result = json.load(response)
                self.assertEqual(result['preparation']['stages'][0]['requests'][0]['reasoning'], 'synthetic private stream')
            with urllib.request.urlopen(base + '/activity') as response:
                self.assertNotIn('synthetic private stream', response.read().decode())
            self.assertNotIn('synthetic private stream', json.dumps(service.store.items('jobs')))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

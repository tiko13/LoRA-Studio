"""Launch installed AI Toolkit with an optional sampling adapter; no backend edits."""
import json
from pathlib import Path
import runpy
import sys
import uuid


def sample_with_workflow(trainer, original, runtime, step=None, is_first=False):
    root = Path(runtime['root'])
    controls = json.loads((root / 'preview-controls.json').read_text(encoding='utf-8'))
    if controls['toolkit']:
        original(trainer, step, is_first)
    if not controls['workflow'] or not trainer.accelerator.is_main_process:
        return
    # Export only the adapter, without extra checkpoints, optimizer saves or retention.
    import torch
    from toolkit.basic import flush
    from studio.integrations import request
    snapshot = root / 'workflow-preview.safetensors'
    # AI Toolkit selects safetensors vs pickle by the final filename extension.
    temporary = snapshot.with_name('workflow-preview.tmp.safetensors')
    if trainer.network is None:
        raise RuntimeError('Workflow previews require an AI Toolkit LoRA network')
    trainer.network.save_weights(str(temporary), dtype=torch.float16, metadata={})
    temporary.replace(snapshot)
    print('Generating Prompt Studio workflow previews', flush=True)
    if callable(getattr(trainer, 'update_status', None)):
        trainer.update_status('running', 'Generating Prompt Studio workflow previews')
    # The installed model contract saves placement/training state before unloading.
    # Keep optimizer state intact. This can still require some VRAM during previews.
    trainer.sd.set_device_state_preset('unload')
    flush()
    result = request(runtime['origin'] + '/api/jobs/' + runtime['job'] + '/workflow-preview',
                     {'token': runtime['token'], 'request_id': uuid.uuid4().hex,
                      'profile_revision': controls['profile_revision'],
                      'step': int(trainer.step_num if step is None else step)}, timeout=7200)
    if not result.get('complete'):
        raise RuntimeError('Workflow preview completion was not confirmed')
    # On transport/generation failure, fail the run while offloaded. Never restore
    # training onto the GPU while an unconfirmed ComfyUI submission may still run.
    trainer.sd.restore_device_state()
    trainer.ensure_params_requires_grad()
    flush()
    print('Prompt Studio workflow previews complete; continuing training', flush=True)


def main():
    config_path = Path(sys.argv[1]).resolve()
    runtime = json.loads((config_path.parent.parent / 'workflow-preview-runtime.json').read_text(encoding='utf-8'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path.cwd()))
    # Run upstream environment/bootstrap code before importing its trainer.
    backend = runpy.run_path(str(Path.cwd() / 'run.py'), run_name='studio_toolkit')
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    original = BaseSDTrainProcess.sample
    BaseSDTrainProcess.sample = lambda self, step=None, is_first=False: sample_with_workflow(
        self, original, runtime, step, is_first)
    backend['main']()


if __name__ == '__main__':
    main()

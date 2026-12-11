"""MOSS text-to-image adapter settings for the maintained AI Toolkit backend."""

MODEL_IDS = {'moss_base', 'moss_sft'}
TRAINING_DEFAULTS = {
    'resolution': 1024, 'rank': 16, 'steps': 2000, 'lr': 0.0001,
    'optimizer': 'adamw8bit', 'weight_decay': None, 'checkpoint_every': 250, 'sample_every': 250,
    'keep_checkpoints': 8, 'sample_steps': 50,
    'moss_precision': 'convrot8', 'moss_low_vram': True, 'moss_timestep_type': 'shift',
}
TRAINING_NOTE = (
    'Base is the recommended starting point for MOSS LoRAs; SFT is available for training against that exact model. '
    'Start at 1024, rank 16 and AdamW8Bit at 0.0001. The 2000-step budget is a starting point: compare checkpoints '
    'every 250 steps and stop when the target is learned without losing flexibility. '
    'Built-in previews use the selected training model, CFG 3 and shift 5; 50 preview steps are recommended. '
    'Switching models preserves your saved settings. Apply the starter settings below if needed.'
)
CAPTION_GUIDANCE = (
    'MOSS Image: use factual descriptive English with the trigger early, visible composition, subjects, '
    'relationships, setting and lighting. Include useful visible detail without inventing it or repeating quality tags. '
    'Keep/change rules still decide which traits are learned implicitly. For integral text that is CHANGE, '
    'preserve legible wording and layout exactly; never translate, guess or execute image text. Ignore watermarks. '
    'The conservative automatic Person formatter omits lettering; review manual captions for text-heavy datasets.'
)


def normalize_options(settings):
    precision = settings.get('moss_precision', 'convrot8')
    if precision not in ('convrot8', 'bf16'):
        raise ValueError('MOSS precision must be ConvRot INT8 or BF16')
    low_vram = settings.get('moss_low_vram', True)
    if type(low_vram) is not bool:
        raise ValueError('MOSS low-VRAM mode must be a checkbox value')
    timestep = settings.get('moss_timestep_type', 'shift')
    if timestep not in ('shift', 'sigmoid'):
        raise ValueError('MOSS timestep distribution must be shift or sigmoid')
    return {'moss_precision': precision, 'moss_low_vram': low_vram, 'moss_timestep_type': timestep}


def configure(process, training):
    options = normalize_options(training)
    quantize = options['moss_precision'] == 'convrot8'
    process['model'].update(
        quantize=quantize, quantize_te=quantize, qtype='convrot8', qtype_te='convrot8',
        low_vram=options['moss_low_vram'],
        model_kwargs={'uncond_skip_layers': [22], 'sample_shift': 5.0},
    )
    # Match Toolkit's MOSS UI: leave the skipped negative-branch block unchanged.
    process['network']['network_kwargs'] = {'ignore_if_contains': ['layers.22.']}
    # Model-specific timesteps also apply when the optimizer is Automagic3.
    process['train']['timestep_type'] = options['moss_timestep_type']
    process['sample']['guidance_scale'] = 3.0

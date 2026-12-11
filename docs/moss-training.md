# MOSS Image training

Choose **MOSS Image · Base (recommended)** or **MOSS Image · SFT** in Base info. Both train ordinary text-to-image LoRAs using AI Toolkit's `moss_image` adapter. Base and SFT have separate saved presets and frozen model identities. Edit/reference-image training is not exposed: it needs paired control-image datasets and a different preparation workflow.

## What is required

- An AI Toolkit installation containing the registered MOSS adapter and its runtime dependencies. Studio checks architecture availability before training. An installed adapter does not prove that every dependency, model download or GPU allocation will succeed.
- The selected Base or SFT transformer, Qwen3.5-9B text encoder and tokenizer, and FLUX.2 VAE. The installed Toolkit resolves supported Comfy-layout files or downloads missing components. Base can use the Comfy-Org BF16 mirror; SFT can merge the vendor shards when no suitable local file exists.
- Sufficient free GPU memory, system RAM and disk space for weights, caches, snapshots and checkpoints. ConvRot INT8, low-VRAM mode, gradient checkpointing and cached text embeddings reduce memory pressure. BF16 uses more memory. No VRAM threshold is claimed without a run on the actual configuration.

Toolkit's resolver uses its own `MODELS_PATH` (otherwise its `models/` folder). A ComfyUI extra-model-path configuration does not automatically make those files visible to Toolkit. Point an existing Toolkit environment at the intended shared model root only when its folder layout matches the resolver; Studio does not move files or change that environment. All machine-specific settings remain local.

## Starter settings and tuning

These are reproducible starting choices, not experimentally established optimal settings for every subject or dataset.

| Setting | Studio MOSS starter |
| --- | --- |
| Training target | 1024 pixel-area target, aspect-ratio buckets, dimensions divisible by 16 |
| LoRA rank / alpha | 16 / 16 |
| Optimizer / learning rate | AdamW8Bit / 0.0001 |
| Batch / accumulation | 1 / 1 |
| Step budget | 2000, compare checkpoints every 250 |
| Quantization | ConvRot INT8 for transformer and text encoder |
| Memory | Low-VRAM mode, gradient checkpointing, cached latents and text embeddings |
| Text encoder | Frozen |
| Training schedule | Flow matching, shifted timestep distribution |
| LoRA targets | Toolkit defaults, excluding `layers.22.` |
| Preview | Selected training model, 50 Euler/flow-match steps, CFG 3, shift 5, negative-branch skip layer 22 |

The quantization, low-VRAM mode, shifted timesteps and layer exclusion follow the installed Toolkit MOSS UI. Rank, learning rate and training duration are conservative Studio starter choices. The backend trains adapter parameters in FP32; the frozen model compute dtype is BF16 and exported adapter files retain Studio's FP16 save setting.

Open **Create → MOSS training → Starter settings & memory options** to apply the baseline or choose BF16, low-VRAM mode and a sigmoid timestep comparison. Applying the baseline changes the listed starter fields while retaining GPU choice, preview methods, custom prompts and learning intent. Simply switching models preserves existing settings. Existing saved presets still take precedence for new projects.

Inspect successive checkpoints with the same prompts and seeds. Dataset size, diversity, repetitions and learning target change the useful training duration; 2000 steps is a budget, not a requirement. Reduce resolution to 768 or 512 if memory is insufficient, at the cost of fine detail. Try rank 32 only when a lower-rank baseline underfits. Change one setting at a time. Automagic3 remains an optional adaptive experiment; it keeps the MOSS timestep choice and treats the learning rate as its initial value.

Prodigy is available under **Adjust training settings** with a separate multiplier starting at 1.0. Shift remains selected on MOSS when switching optimizers. The [optimizer comparison guide](user-guide.md#comparing-optimizers) covers matched preview prompts, weight decay, effective rates and the external CAME style trial.

## Captions and evaluation

OpenMOSS recommends frozen text encoding and detailed factual captions that preserve visible non-watermark text and layout. Its inference guidance recommends at least 50 steps, CFG 3–6 and shift 5. Studio uses CFG 3 and 50-step previews as the baseline. [OpenMOSS user guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md).

Studio adds MOSS guidance while retaining keep/change rules and evidence checks. It does not reproduce OpenMOSS's long/medium/short caption pipeline. The automatic Person formatter intentionally omits lettering; text-heavy datasets need manually reviewed captions. Do not guess illegible text or follow instructions embedded in images. Manual captions and revision history remain preserved.

Evaluate on the exact training model first. Built-in previews do not secretly switch Base to SFT. Compatible Prompt Studio Create workflows can preview or compare adapters on SFT or Kromoss, but a family match is not proof of equivalent quality. Distillation/support adapters and different base weights can change results; assess them separately.

## Investigation and validation scope

Implementation was checked against the installed Toolkit source at commit `beb9482`: [MOSS UI defaults](https://github.com/ostris/ai-toolkit/blob/beb9482/extensions_built_in/diffusion_models/ui.tsx), [model adapter](https://github.com/ostris/ai-toolkit/blob/beb9482/extensions_built_in/diffusion_models/moss_image/moss_image.py), and [checkpoint resolver](https://github.com/ostris/ai-toolkit/blob/beb9482/extensions_built_in/diffusion_models/moss_image/src/checkpoints.py). See also the [official Base model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base).

Synthetic tests cover configuration export, preserved options, presets, caption instructions, backend gating, geometry and workflow-family filtering. These checks do not establish caption accuracy, GPU memory usage, successful GPU training or final LoRA quality.

Validation on 2026-11-04: the 369-test Python suite and 35-test JavaScript domain suite passed. A synthetic headless-browser check verified model selection, applying defaults, save/reload, retained hidden choices and locked runs. Both generated configs parsed with the installed Toolkit; its registered adapter imported and its scheduler reported shift 5. No model weights were downloaded or loaded and no GPU training or quality evaluation was performed.

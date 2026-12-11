import {escapeHTML as h} from './domain.js';
export const promptMode=p=>p.sample_prompt_mode||(p.sample_prompts?.trim()?'manual':'automatic');
export function optimizerFields(project) {
  const t = project.training;
  const optimizer = t.optimizer || 'adamw8bit';
  const options = [['adamw8bit','AdamW8Bit'], ['automagic3','Automagic3'], ['prodigy','Prodigy']];
  const choices = options.map(([key,label]) =>
    `<option value="${key}" ${optimizer===key?'selected':''}>${label}</option>`).join('');
  const rate = optimizer === 'prodigy'
    ? `<label class="field">Prodigy multiplier<input type="number" data-field="training.prodigy_multiplier" min="0.1" step="any" value="${h(t.prodigy_multiplier ?? 1)}"><small>Start at 1. Toolkit estimates the effective learning rate during training.</small></label>`
    : `<label class="field">${optimizer==='automagic3'?'Starting learning rate':'Learning rate'}<input type="number" data-field="training.lr" min="0.000001" max="0.01" step="any" value="${h(t.lr)}">${project.model==='krea2' && optimizer==='adamw8bit' ? '<small>For a subject that underfits at 0.0001, compare 0.0003 at the same rank on Krea Turbo.</small>' : ''}</label>`;
  const timestep = project.model === 'krea2'
    ? `<label class="field">Krea training timesteps<select data-field="training.krea_timestep_type"><option value="sigmoid" ${t.krea_timestep_type!=='linear'?'selected':''}>Sigmoid</option><option value="linear" ${t.krea_timestep_type==='linear'?'selected':''}>Linear</option></select></label>` : '';
  const decay = {adamw8bit:'0.01', automagic3:'0.0001', prodigy:'0'}[optimizer];
  return `<label class="field">Optimizer<select data-field="training.optimizer">${choices}</select></label>${rate}${timestep}
    <label class="field">Weight decay<input type="number" data-field="training.weight_decay" min="0" max="1" step="any" placeholder="Default · ${decay}" value="${h(t.weight_decay ?? '')}"><small>Set the same value across runs for a matched optimizer comparison.</small></label>`;
}
export function applyModelDefaults(project,model){
  if(!model?.training_defaults||model.id!==project.model||project.preparation_lock)return false;
  project.training={...project.training,...model.training_defaults};
  project.training_preset='';
  return true;
}
export function modelTrainingPanel(project,model){
  if(!model?.training_defaults)return '';
  const t=project.training;
  return `<section class="card"><h3>MOSS training</h3><p class="muted">${h(model.training_note)}</p><details><summary>Starter settings & memory options</summary><p>ConvRot INT8 reduces model memory. BF16 needs substantially more memory; low-VRAM mode trades speed for memory. The text encoder stays frozen and its embeddings are cached.</p><button data-action="model-training-defaults" ${project.preparation_lock?'disabled':''}>Apply MOSS starter settings</button><div class="form-grid extra-rules"><label class="field">Weight precision<select data-field="training.moss_precision"><option value="convrot8" ${(t.moss_precision||'convrot8')==='convrot8'?'selected':''}>ConvRot INT8 (recommended)</option><option value="bf16" ${t.moss_precision==='bf16'?'selected':''}>BF16 (more memory)</option></select></label><label class="field">Training timesteps<select data-field="training.moss_timestep_type"><option value="shift" ${(t.moss_timestep_type||'shift')==='shift'?'selected':''}>Shift (Toolkit default for MOSS)</option><option value="sigmoid" ${t.moss_timestep_type==='sigmoid'?'selected':''}>Sigmoid (comparison experiment)</option></select></label><div class="field"><span>Memory use</span><label class="checkbox"><input type="checkbox" data-field="training.moss_low_vram" ${t.moss_low_vram!==false?'checked':''}> Low-VRAM mode</label></div></div></details></section>`;
}
export function presetPanel(project,presets=[]){
  const choices=presets.filter(p=>p.model===project.model),selected=choices.find(p=>p.id===project.training_preset);
  if(!choices.length)return '';
  return `<section class="card"><h3>Training preset</h3><p class="muted">${project.preparation_lock?'Saved preset settings are fixed for this run.':selected?`Based on ${h(selected.name)}. Settings remain editable.`:'Apply a saved baseline, then adjust any setting if needed.'} Your target, GPU selection and custom prompts stay unchanged.</p><div class="preset-controls"><label class="field">Preset<select id="training-preset">${choices.map(p=>`<option value="${h(p.id)}" ${p.id===selected?.id?'selected':''}>${h(p.name)}${p.default?' · default for new projects':''}</option>`).join('')}</select></label><button data-action="apply-preset">Apply preset</button></div></section>`;
}
export function previewPanel(project, suite, busy=false) {
  const mode=promptMode(project);
  const selector=`<label class="field">Prompt source<select data-field="sample_prompt_mode">
    <option value="automatic" ${mode==='automatic'?'selected':''}>Automatic · tailor to target and dataset</option>
    <option value="optimizer_check" ${mode==='optimizer_check'?'selected':''}>Optimizer comparison · matched trigger control</option>
    <option value="manual" ${mode==='manual'?'selected':''}>Custom · use my prompts</option></select></label>`;
  let content;
  if (mode==='manual') {
    const history=project.sample_prompt_history || [];
    const restore=history.length ? `<details><summary>Previous custom prompts</summary><select id="prompt-history">${history.map((row,index)=>`<option value="${index}">${h(new Date(row.at*1000).toLocaleString())}</option>`).reverse().join('')}</select><button data-action="restore-preview-prompts">Restore selected version</button></details>` : '';
    content=`<label class="field">Preview prompts<textarea data-field="sample_prompts" placeholder="One prompt per line">${h(project.sample_prompts||'')}</textarea><small>Up to 12 prompts. Switching sources keeps this text for later.</small></label>${restore}`;
  } else {
    const rows=suite?.prompts || [];
    const list=rows.length ? `<ol class="preview-prompt-list">${rows.map(p=>`<li><span class="badge">${h(p.role)}</span><p>${h(p.text)}</p></li>`).join('')}</ol>` : '';
    const actions=mode==='automatic' ? `<div class="actions"><button data-action="generate-previews" ${busy?'disabled':''}>${busy?'Generating…':suite?.needs_generation?'Generate now':'Regenerate prompts'}</button><button data-action="edit-previews">Edit these prompts</button></div>` : '';
    content=`<p class="muted">${h(suite?.note || (mode==='automatic'?'Prompts are tailored to the target, keep/change rules and prepared captions.':'The changed scene is repeated with the same seed and dimensions.'))}</p>${list}${actions}`;
  }
  return `<section class="card preview-settings"><h3>Training preview prompts</h3>${selector}${content}</section>`;
}

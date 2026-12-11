import {escapeHTML as h} from './domain.js';

export function previewMethodsPanel(project, connected, catalog={}) {
  const t=project.training, enabled=Boolean(t.sample_workflow), selected=t.sample_workflow_id||'';
  const workflows=catalog.workflows||[], present=workflows.some(w=>w.id===selected);
  return `<section class="preview-methods"><h3>Previews</h3><div class="actions"><label class="comparison-check"><input type="checkbox" data-field="training.sample_toolkit" ${t.sample_toolkit!==false?'checked':''}> ${project.model==='krea2'?'RAW (AI Toolkit)':'Training base (AI Toolkit)'}</label>${connected||enabled?`<label class="comparison-check"><input type="checkbox" data-field="training.sample_workflow" ${enabled?'checked':''}> Prompt Studio workflow</label>`:''}</div>${enabled?`<label class="field">Preview workflow<select data-field="training.sample_workflow_id" ${catalog.loading?'disabled':''}><option value="">Select a Create workflow</option>${selected&&!present?`<option value="${h(selected)}" selected>Saved workflow · ${h(selected)}</option>`:''}${workflows.map(w=>`<option value="${h(w.id)}" ${w.id===selected?'selected':''}>${h(w.name)}</option>`).join('')}</select></label><button data-action="preview-workflow-settings" ${connected?'':'disabled'}>Workflow settings…</button> <button data-action="refresh-preview-workflows" ${catalog.loading?'disabled':''}>${catalog.loading?'Loading workflows…':'Refresh workflows'}</button>${catalog.error?`<p class="note warning" role="alert">${h(catalog.error)}</p>`:catalog.workflows&&!workflows.length?'<p class="note warning">No compatible Create workflows found. Refresh workflows in Prompt Studio, then try again.</p>':''}<p class="muted"><small>Workflow settings let you choose the model, LoRA strength, size and sampler overrides. Both methods use the run’s frozen prompts and seed. Training waits while Prompt Studio renders; models move to CPU and back, so previews take longer and need enough system RAM. Optimizer state remains in GPU memory.</small></p>${!connected?'<p class="note warning">Connect to Prompt Studio or uncheck workflow previews before training.</p>':''}`:''}${t.sample_toolkit===false&&!enabled?'<p class="muted">No preview method selected. Training previews are disabled.</p>':''}${project.preparation_lock?'<p class="muted">Change sampling methods for this run in the <button data-goto="dashboard">Training dashboard</button>.</p>':''}</section>`;
}

export function createPreviewMethods({api,getProject,render}) {
  const cache=new Map();
  const key=p=>`${p.id}:${p.model}`;
  async function load(force=false) {
    const project=getProject();if(!project)return;
    const id=key(project), previous=cache.get(id);
    if(previous?.loading||(!force&&previous))return;
    const entry={...previous,loading:true,error:''};cache.set(id,entry);
    try { Object.assign(entry,await api(`/projects/${project.id}/preview-workflows`)); }
    catch(error) { entry.error=error.message; }
    finally { entry.loading=false;if(getProject()&&key(getProject())===id)render(); }
  }
  return {load,panel(project,connected) {
    if(project.training.sample_workflow&&connected&&!project.preparation_lock&&!cache.has(key(project)))void load();
    return previewMethodsPanel(project,connected,cache.get(key(project)));
  }};
}

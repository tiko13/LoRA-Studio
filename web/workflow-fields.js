import {escapeHTML as h} from './domain.js';
import {comparisonSizeControls,comparisonSizeSettings} from './comparison-size.js';

export function workflowFields(workflows,draft) {
  return `<label class="field">Create workflow<select name="workflow">${workflows.map(p=>`<option value="${h(p.id)}" ${draft.workflow===p.id?'selected':''}>${h(p.name)}</option>`).join('')}</select></label><div id="comparison-workflow-controls"></div>
      <label class="field">LoRA strength<input name="strength" type="number" min="-100" max="100" step="0.05" value="${h(draft.strength??1)}" required></label><details class="comparison-advanced"><summary>Generation settings</summary><p class="muted">Supporting LoRAs remain fixed. Leave Steps and CFG blank to use workflow defaults.</p>${comparisonSizeControls(draft)}<div class="form-grid"><label class="field">Steps<input name="steps" type="number" min="1" max="200" placeholder="Workflow default" value="${h(draft.steps??'')}"></label><label class="field">CFG<input name="cfg" type="number" min="0" max="100" step="0.1" placeholder="Workflow default" value="${h(draft.cfg??'')}"></label></div></details>`;
}

export function bindWorkflowFields(form,workflows,draft) {
  const modelDraft={...(draft.models||{})};
  function profile(){return workflows.find(p=>p.id===form.elements.workflow.value);}
  function workflow(){
    const p=profile();
    form.querySelector('#comparison-workflow-controls').innerHTML=`${p.comparison_loras.length>1?`<label class="field">LoRA target<select name="loader">${p.comparison_loras.map(n=>`<option value="${h(n.id)}" ${draft.loader===String(n.id)?'selected':''}>${h(n.loraType)} · node ${h(n.id)}</option>`).join('')}</select></label>`:`<input name="loader" type="hidden" value="${h(p.comparison_loras[0].id)}">`}${p.modelNodes?.length?p.modelNodes.map(n=>`<label class="field">Model${p.modelNodes.length>1?` · ${h(n.modelType)}`:''}<select data-comparison-model="${h(n.id)}">${n.choices.map(m=>`<option value="${h(m.name)}" ${(modelDraft[n.id]??n.modelName)===m.name?'selected':''}>${h(m.label||m.name)}</option>`).join('')}</select></label>`).join(''):'<p class="muted">Model: fixed by the workflow</p>'}`;
    const adjustable=p.comparison_samplers.some(id=>p.snapshot.output[id].class_type==='KCPP_PromptStudioSampler');
    for(const name of ['steps','cfg']){form.elements[name].disabled=!adjustable;form.elements[name].placeholder=adjustable?'Workflow default':'Fixed by workflow';}
    sizeControls();
  }
  function sizeControls(){
    const supported=profile().comparison_resolution,aspect=form.elements.aspect_ratio.value;
    form.elements.aspect_ratio.disabled=!supported;
    for(const name of ['megapixels','multiple'])form.elements[name].disabled=!supported||!aspect||aspect==='saved';
    form.querySelector('#comparison-size-help').textContent=!supported?'Resolution is fixed by this workflow.':aspect==='saved'?'Saved dimensions are preserved. Choose an aspect ratio to use the new size selector.':!aspect?'Use the resolution saved in the workflow.':'1 MP ≈ 1024 × 1024 at square. Dimensions round to the selected multiple.';
  }
  function read(submission=true) {
    const value={workflow:form.elements.workflow.value,
      loader:form.elements.loader.value,models:Object.fromEntries([...form.querySelectorAll('[data-comparison-model]')].map(e=>[e.dataset.comparisonModel,e.value])),
      strength:Number(form.elements.strength.value)};
    Object.assign(value,comparisonSizeSettings(form.elements,draft,!submission||profile().comparison_resolution));
    for(const name of ['steps','cfg'])if(!form.elements[name].disabled&&form.elements[name].value!=='')value[name]=Number(form.elements[name].value);
    return value;
  }
  workflow();
  form.addEventListener('change',event=>{
    if(event.target.name==='workflow'){
      for(const el of form.querySelectorAll('[data-comparison-model]'))modelDraft[el.dataset.comparisonModel]=el.value;
      workflow();
    }else if(event.target.name==='aspect_ratio'){
      sizeControls();
    }
  });
  return {read,sizeControls};
}

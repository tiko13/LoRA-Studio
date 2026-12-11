import {workflowFields,bindWorkflowFields} from './workflow-fields.js';

export async function previewWorkflowDialog({load,settings,save}) {
  const dialog=document.createElement('dialog');
  dialog.setAttribute('aria-label','Prompt Studio sampling settings');
  dialog.innerHTML='<div class="modal-head"><h2>Prompt Studio sampling settings</h2><button type="button" aria-label="Close dialog">✕</button></div><p role="status">Loading compatible Create workflows…</p>';
  document.body.append(dialog);
  dialog.addEventListener('close',()=>dialog.remove(),{once:true});
  dialog.querySelector('button').onclick=()=>dialog.close();
  dialog.showModal();
  const status=dialog.querySelector('[role=status]');
  try {
    const {workflows}=await load();
    if(!dialog.open)return;
    if(!workflows.length)throw Error('No compatible Create workflows found. Refresh workflows in Prompt Studio.');
    const draft={...settings};
    if(!draft.aspect_ratio&&!draft.width)draft.aspect_ratio='';
    const form=document.createElement('form');
    status.textContent='Each workflow sample uses the run’s preview prompts and seed.';
    form.innerHTML=workflowFields(workflows,draft)+'<p class="warning" role="alert"></p><div class="actions end"><button class="primary" type="submit">Save settings</button></div>';
    dialog.append(form);
    const fields=bindWorkflowFields(form,workflows,draft);
    const submit=form.querySelector('[type=submit]');
    form.onsubmit=async event=>{
      event.preventDefault();
      event.stopPropagation();
      if(submit.disabled)return;
      submit.disabled=true;
      try {await save(fields.read());dialog.close();}
      catch(error){form.querySelector('[role=alert]').textContent=error.message;}
      finally{submit.disabled=false;}
    };
  } catch(error){status.textContent=error.message;}
}

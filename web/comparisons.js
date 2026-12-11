import {escapeHTML as h} from './domain.js';
import {comparisonSizeSummary} from './comparison-size.js';

import {workflowFields,bindWorkflowFields} from './workflow-fields.js';

const imageURL=(id,name)=>`/api/comparisons/${encodeURIComponent(id)}/images/${encodeURIComponent(name)}`;
const cellSizeKey='lora-studio.comparison-cell-size';
const normalizeCellSize=value=>Number.isFinite(Number(value))&&Number(value)>0?Math.max(120,Math.min(420,Math.round(Number(value)/20)*20)):220;
const comparisonActive=c=>['preparing','running','stopping'].includes(c.status);
function deleteButton(c){
  return `<button class="quiet danger" data-delete-comparison="${h(c.id)}" ${comparisonActive(c)?'disabled title="Stop the comparison before deleting it"':''}>Delete comparison</button>`;
}

export function selectedCheckpoints(paths,draft){
  if(!Array.isArray(draft.checkpoints))return paths;
  const selected=new Set(draft.checkpoints);
  if(Array.isArray(draft.knownCheckpoints)){
    const known=new Set(draft.knownCheckpoints);
    return paths.filter(path=>selected.has(path)||!known.has(path));
  }
  // Older drafts only recorded checked boxes. Keep their choices and add later continuations.
  const continuation=path=>Number(/^output\/continuation-(\d+)\//.exec(path)?.[1]||0);
  const lastContinuation=draft.checkpoints.reduce((last,path)=>Math.max(last,continuation(path)),0);
  return paths.filter(path=>selected.has(path)||continuation(path)>lastContinuation);
}

function extendButton(c,continued){
  if(!continued || comparisonActive(c) || c.status==='deleting')return '';
  return `<button data-extend-comparison="${h(c.id)}">Extend comparison</button>`;
}

const savedPrompts=settings=>settings.prompts??[settings.prompt];
const quantity=(n,unit)=>`${n} ${unit}${n===1?'':'s'}`;

export function comparisonDraft(draft,options){
  if(draft.prompts)return {prompts:draft.prompts,seeds:draft.seeds??[42]};
  const legacyPrompt=draft.prompt!=null&&draft.prompt!==options.prompt;
  const legacySeeds=draft.seeds&&draft.seeds.join(',')!=='42,12345';
  return {prompts:legacyPrompt||legacySeeds?[draft.prompt??options.prompt]:(options.prompts??[options.prompt]),
    seeds:legacyPrompt||legacySeeds?(draft.seeds??[42]):[42]};
}

export function comparisonList(comparisons=[],continued=false){
  return `<section class="card comparison-history"><h3>Checkpoint comparisons</h3>${comparisons.length?comparisons.map(c=>`<div class="comparison-history-row"><button class="comparison-saved" data-comparison-open="${h(c.id)}"><span><strong>${h(c.workflow_name)}</strong><small>${h(new Date(c.created*1000).toLocaleString())} · ${c.columns.length} columns × ${quantity(savedPrompts(c.settings).length,'prompt')} × ${quantity(c.settings.seeds.length,'seed')}</small></span><span>${c.cells.filter(x=>x.status==='complete').length}/${c.cells.length} · ${h(c.status)}</span></button>${extendButton(c,continued)}${deleteButton(c)}</div>`).join(''):'<p class="muted">Compare saved checkpoints with the same prompts and seeds. Generated comparisons stay with this run.</p>'}</section>`;
}

export function comparisonGrid(c,cellSize=220,continued=false){
  cellSize=normalizeCellSize(cellSize);
  const active=comparisonActive(c),done=c.cells.filter(x=>x.status==='complete').length;
  const prompts=savedPrompts(c.settings);
  const rows=prompts.flatMap((prompt,index)=>c.settings.seeds.map(seed=>({prompt,index,seed})));
  const actions=[];
  if(c.status!=='deleting'){
    if(active)actions.push(`<button data-comparison-action="stop" ${c.status==='stopping'?'disabled':''}>Stop after current image</button>`);
    else{
      if(done<c.cells.length)actions.push('<button class="primary" data-comparison-action="retry">Resume / retry failed</button>');
      actions.push(extendButton(c,continued));
      actions.push('<button data-comparison-rerun>Re-run comparison</button>');
    }
    actions.push(`<a class="button" href="/api/comparisons/${h(c.id)}/grid" download>Download grid</a>`);
  }
  actions.push(deleteButton(c));
  return `<section class="card comparison-view" style="--comparison-cell-size:${cellSize}px"><div class="card-head"><div><span class="eyebrow">CHECKPOINT COMPARISON</span><h2>${h(c.workflow_name)}</h2><p>${done}/${c.cells.length} images · ${h(c.status)} · strength ${h(c.settings.strength)}</p></div><button data-comparison-back>Back to results</button></div>
    ${c.error?`<p class="note warning" role="alert">${h(c.error)}</p>`:''}
    <div class="actions">${actions.join('')}</div>
    <details><summary>Prompts & settings</summary><ol>${prompts.map(prompt=>`<li class="comparison-prompt">${h(prompt)}</li>`).join('')}</ol><p class="muted">${h(Object.values(c.settings.models).join(' · ')||'Workflow model')} · ${h(comparisonSizeSummary(c.settings))} · ${c.settings.steps??'Workflow'} steps · CFG ${c.settings.cfg??'workflow'}</p></details>
    <p class="muted">Each row uses the same prompt and seed across checkpoints. Click an image to enlarge it.</p>
    <div class="comparison-toolbar"><label for="comparison-cell-size">Cell size</label><input id="comparison-cell-size" type="range" min="120" max="420" step="20" value="${cellSize}" aria-valuetext="${cellSize} pixels"><output for="comparison-cell-size">${cellSize} px</output></div>
    <div class="comparison-scroll" tabindex="0" aria-label="Checkpoint comparison grid"><table class="comparison-grid"><thead><tr><th scope="col">${prompts.length>1?'Prompt / seed':'Seed'}</th>${c.columns.map(col=>`<th scope="col">${h(col.label)}</th>`).join('')}</tr></thead><tbody>${rows.map(({prompt,index,seed})=>`<tr><th scope="row" title="${h(prompt)}">${prompts.length>1?`Prompt ${index+1}<br>${h(prompt.length>64?prompt.slice(0,64)+'…':prompt)}<br>Seed `:''}${seed}</th>${c.columns.map((column,col)=>{
      const cell=c.cells.find(x=>x.column===col&&x.seed===seed&&(x.prompt_index??0)===index);
      const label=h(`${column.label}, prompt ${index+1}, seed ${seed}`);
      return `<td data-cell="${h(cell.id)}">${cell.images.length?cell.images.map(name=>`<button class="comparison-image" data-image-preview="${imageURL(c.id,name)}" aria-label="Enlarge ${label}"><img src="${imageURL(c.id,name)}" alt="${label}" loading="lazy"></button>`).join(''):`<div class="comparison-placeholder"><span>${h(cell.status)}</span>${cell.error?`<small>${h(cell.error)}</small>`:''}</div>`}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table></div></section>`;
}

export function checkpointComparison({api,modal,toast,refreshResults,hasContinuation=()=>false}){
  let selected=null,activeJob=null,polling=false,generation=0,dialogRequest=0;
  let cellSize=220;try{cellSize=normalizeCellSize(localStorage.getItem(cellSizeKey));}catch{}
  const drafts=new Map(),viewports=new Map();
  const $=s=>document.querySelector(s);
  function draw(data){
    const previous=$('.comparison-scroll'),left=previous?.scrollLeft,top=previous?.scrollTop;
    const previousStatus=selected;selected=data;
    if(previousStatus&&previousStatus.id===data.id&&JSON.stringify(previousStatus)===JSON.stringify(data))return;
    const next=document.createElement('div');next.innerHTML=comparisonGrid(data,cellSize,hasContinuation(data.job));
    if(previous?.dataset.comparison===data.id){
      const table=previous.querySelector('table');
      if(table.rows[0].cells.length!==data.columns.length+1)table.replaceWith(next.querySelector('table'));
      else for(const cell of next.querySelectorAll('[data-cell]')){const old=previous.querySelector(`[data-cell="${cell.dataset.cell}"]`);if(old&&old.innerHTML!==cell.innerHTML)old.innerHTML=cell.innerHTML;}
      // Keep the slider, focus, open settings and grid mounted during progress updates.
      const view=$('.comparison-view');
      for(const selector of ['.card-head','.actions'])view.querySelector(selector).replaceWith(next.querySelector(selector));
      const oldError=view.querySelector('[role=alert]'),newError=next.querySelector('[role=alert]');
      if(oldError)oldError.remove();if(newError)view.querySelector('.actions').before(newError);
      return;
    }
    $('#content').replaceChildren(...next.childNodes);
    $('.workspace').classList.add('comparison-workspace');
    $('.comparison-scroll').dataset.comparison=data.id;
    const viewport=previous?{left,top}:viewports.get(data.id);
    if(viewport){$('.comparison-scroll').scrollLeft=viewport.left;$('.comparison-scroll').scrollTop=viewport.top;}
  }
  document.addEventListener('input',event=>{
    if(event.target.id!=='comparison-cell-size'||!selected)return;
    cellSize=normalizeCellSize(event.target.value);
    $('.comparison-view').style.setProperty('--comparison-cell-size',`${cellSize}px`);
    event.target.setAttribute('aria-valuetext',`${cellSize} pixels`);
    $('.comparison-toolbar output').textContent=`${cellSize} px`;
    try{localStorage.setItem(cellSizeKey,String(cellSize));}catch{}
  });
  async function open(identity){
    const version=++generation;selected=null;
    let data;
    try{data=await api('/comparisons/'+identity);}
    catch(e){if(version!==generation)return;if(e.status===404){leave();await refreshResults();return;}throw e;}
    if(version!==generation)return;
    activeJob=data.job;draw(data);
  }
  function leave(){const scroller=$('.comparison-scroll');if(selected&&scroller)viewports.set(selected.id,{left:scroller.scrollLeft,top:scroller.scrollTop});generation++;dialogRequest++;selected=null;activeJob=null;$('.workspace')?.classList.remove('comparison-workspace');}
  async function poll(){
    if(!selected||polling||document.hidden)return;
    const id=selected.id,version=generation;polling=true;
    try{const data=await api('/comparisons/'+id);if(version===generation&&selected?.id===id)draw(data);}
    catch(e){if(version===generation){if(e.status===404){leave();await refreshResults();}else toast(e.message,true);}}finally{polling=false;}
  }
  setInterval(poll,2500);
  async function setup(job,results,initial=null){
    activeJob=job;
    const request=++dialogRequest;
    modal('Compare checkpoints','<p id="comparison-loading" role="status">Loading compatible Create workflows from Prompt Studio…</p>');
    const loading=$('#comparison-loading');
    let options;
    try{options=await api(`/jobs/${job}/comparison-options`);}catch(e){const stale=e.status===404&&/route not found/i.test(e.message);if(request===dialogRequest&&loading.isConnected&&$('#modal').open)modal('Compare checkpoints',`<p class="note warning">${h(stale?'LoRA Studio is still running an older backend. Stop and relaunch LoRA Studio, then refresh this page.':e.message)}</p><p>${stale?'Reopening the launcher while Studio is running only opens its existing window.':'Check the Prompt Studio connection in Settings. Saved comparison images remain available offline.'}</p>`);return;}
    if(!$('#modal').open||request!==dialogRequest||!loading.isConnected)return;
    if(!options.workflows.length){modal('Compare checkpoints','<p>No compatible Create workflows are available. Open Prompt Studio and refresh its workflows. A workflow needs a matching LoRA type, a controllable seed, and an image result. Edit and reference-image workflows are excluded.</p>');return;}
    const ready=results.checkpoints.filter(c=>c.ready).sort((a,b)=>(a.step??Infinity)-(b.step??Infinity)||Number(a.final)-Number(b.final));
    let stored={};try{stored=JSON.parse(localStorage.getItem('lora-studio.comparison-draft.'+job)||'{}')||{};}catch{}
    const draft=initial||drafts.get(job)||stored;
    const defaults=comparisonDraft(draft,options);
    const knownCheckpoints=ready.map(c=>c.path);
    const chosen=selectedCheckpoints(knownCheckpoints,draft);
    modal('Compare checkpoints',`<form id="comparison-form"><p class="muted">Requires Prompt Studio · Create workflows only</p>
      <fieldset class="comparison-checkpoints"><legend>Checkpoints</legend><div class="actions"><button type="button" data-select-checkpoints="all">Select all</button><button type="button" data-select-checkpoints="none">Select none</button></div><div class="checkpoint-options">${ready.map(c=>`<label><input type="checkbox" name="checkpoint" value="${h(c.path)}" ${chosen.includes(c.path)?'checked':''}><span>${c.final?'Final · ':''}${c.step===null?h(c.name):`Step ${c.step.toLocaleString()}`}<small>${h(c.name)}</small></span></label>`).join('')}</div></fieldset>
      ${workflowFields(options.workflows,draft)}
      <fieldset class="comparison-checkpoints"><legend>Comparison prompts</legend>
      <p class="muted">Edit the shots for this comparison. Leave a prompt blank to skip it.</p>
      ${(options.prompts??[options.prompt]).map((_,i)=>`<label class="field">Prompt ${i+1}<textarea name="prompt" rows="2" maxlength="16000">${h(defaults.prompts[i]??'')}</textarea></label>`).join('')}
      <div class="actions">${options.prompts?'<button type="button" data-default-prompts>Use suggested prompts</button>':''}${options.trigger?`<button type="button" data-insert-trigger>Insert trigger</button><span class="muted">${h(options.trigger)}</span>`:''}</div></fieldset>
      <label class="field">Seeds<input name="seeds" value="${h(defaults.seeds.join(', '))}" required><small>Each prompt uses the same seed across checkpoints. Separate additional seeds with commas.</small></label><div class="actions"><button type="button" data-random-seeds>Randomize seeds</button></div>
      <label class="comparison-check"><input type="checkbox" name="baseline" ${draft.baseline?'checked':''}> Include baseline without the trained LoRA</label>
      <p id="comparison-count" aria-live="polite"></p><p id="comparison-error" class="warning" role="alert"></p><div class="actions end"><button type="submit" class="primary">Generate comparison</button></div></form>`);
    const form=$('#comparison-form');let busy=false;
    const promptFields=[...form.querySelectorAll('textarea[name=prompt]')];
    let activePrompt=promptFields[0];
    for(const field of promptFields)field.onfocus=()=>{activePrompt=field;};
    const fields=bindWorkflowFields(form,options.workflows,draft);
    function read(submission=false){
      const prompts=promptFields.map(field=>field.value);
      return {...fields.read(submission),checkpoints:[...form.querySelectorAll('[name=checkpoint]:checked')].map(e=>e.value),
        prompts:submission?prompts.filter(p=>p.trim()):prompts,...(!options.prompts?{prompt:prompts[0]}:{}),
        seeds:form.elements.seeds.value.split(/[\s,]+/).filter(Boolean).map(Number),baseline:form.elements.baseline.checked};
    }
    function update(){
      fields.sizeControls();
      const v=read(),columns=v.checkpoints.length+Number(v.baseline);
      const seeds=new Set(v.seeds).size,prompts=v.prompts.filter(p=>p.trim()).length,count=columns*seeds*prompts;
      const saved={...v,knownCheckpoints,aspect_ratio:form.elements.aspect_ratio.value,
        megapixels:Number(form.elements.megapixels.value),multiple:Number(form.elements.multiple.value)};
      drafts.set(job,saved);
      try{localStorage.setItem('lora-studio.comparison-draft.'+job,JSON.stringify(saved));}catch{}
      $('#comparison-count').textContent=`${quantity(v.checkpoints.length,'checkpoint')}${v.baseline?' + baseline':''} × ${quantity(prompts,'prompt')} × ${quantity(seeds,'seed')} = ${quantity(count,'image')}`;
      form.querySelector('[type=submit]').disabled=busy||!v.checkpoints.length||!prompts||!seeds||count>options.max_cells;
      if(count>options.max_cells)$('#comparison-count').textContent+=` · Maximum ${options.max_cells}`;
    }
    update();
    form.oninput=update;
    form.onchange=update;
    form.onclick=e=>{const b=e.target.closest('button');if(!b)return;
      if(b.dataset.selectCheckpoints){form.querySelectorAll('[name=checkpoint]').forEach(el=>el.checked=b.dataset.selectCheckpoints==='all');update();}
      if(b.hasAttribute('data-default-prompts')){promptFields.forEach((field,i)=>field.value=options.prompts[i]);update();}
      if(b.hasAttribute('data-insert-trigger')){if(!activePrompt.value.includes(options.trigger))activePrompt.value=(activePrompt.value.trim()+' '+options.trigger).trim();activePrompt.focus();update();}
      if(b.hasAttribute('data-random-seeds')){const n=Math.max(1,Math.min(16,read().seeds.length));form.elements.seeds.value=[...crypto.getRandomValues(new Uint32Array(n))].join(', ');update();}
    };
    form.onsubmit=async e=>{e.preventDefault();if(busy)return;const value=read(true),version=++generation;busy=true;update();$('#comparison-error').textContent='';
      try{const data=await api(`/jobs/${job}/comparisons`,'POST',value);if(version===generation&&form.isConnected&&$('#modal').open){$('#modal').close();await open(data.id);}}
      catch(error){if(version===generation&&form.isConnected)form.querySelector('#comparison-error').textContent=error.message;}finally{busy=false;if(form.isConnected)update();}
    };
  }
  async function pickExtension(id){
    const request=++dialogRequest;
    modal('Extend comparison','<p id="extension-loading" role="status">Checking for new checkpoints…</p>');
    const loading=$('#extension-loading');
    const current=element=>request===dialogRequest&&element.isConnected&&$('#modal').open;
    const path=`/comparisons/${encodeURIComponent(id)}/extend`;
    let options;
    try{options=await api(path);}
    catch(error){if(current(loading))modal('Extend comparison',`<p class="note warning" role="alert">${h(error.message)}</p>`);return;}
    if(!current(loading))return;
    const {checkpoints,rows=options.seeds.length,cells,max_cells:limit}=options;
    if(!checkpoints.length){
      modal('Extend comparison','<p>No newly trained checkpoints are available to add to this comparison.</p>');return;
    }
    const capacity=Math.floor((limit-cells)/rows);
    if(capacity<1){
      modal('Extend comparison',`<p>Adding a checkpoint needs ${rows} more tiles. This grid has ${cells} of ${limit} tiles. Use Compare checkpoints in Results to start another grid.</p>`);return;
    }
    modal('Extend comparison',`<form id="extend-comparison-form">
      <p>Each selected checkpoint adds one column using the saved workflow, prompts, seeds and generation settings.</p>
      <fieldset class="comparison-checkpoints"><legend>New checkpoints</legend><div class="checkpoint-options">${checkpoints.map((c,i)=>`<label><input type="checkbox" name="checkpoint" value="${h(c.path)}" ${i<capacity?'checked':''}><span>${h(c.label)}<small>${h(c.name)}</small></span></label>`).join('')}</div></fieldset>
      <p data-count aria-live="polite"></p><p data-error class="warning" role="alert"></p>
      <div class="actions end"><button type="button" data-action="close-modal">Cancel</button><button type="submit" class="primary">Extend comparison</button></div></form>`);
    const form=$('#extend-comparison-form');
    const chosen=()=>Array.from(form.querySelectorAll('[name=checkpoint]:checked'),el=>el.value);
    let busy=false;
    function update(){
      const count=chosen().length;
      form.querySelector('[data-count]').textContent=`${count*rows} new tiles · ${cells+count*rows} of ${limit} total`;
      form.querySelector('[type=submit]').disabled=busy||!count||count>capacity;
    }
    update();
    form.onchange=update;
    form.onsubmit=async e=>{
      e.preventDefault();
      const checkpoints=chosen();
      if(busy||!checkpoints.length||checkpoints.length>capacity)return;
      busy=true;update();form.querySelector('[data-error]').textContent='';
      try{
        await api(path,'POST',{checkpoints});
        if(current(form)){$('#modal').close();await open(id);}
      }catch(error){if(current(form))form.querySelector('[data-error]').textContent=error.message;else if(request===dialogRequest)toast(error.message,true);}
      finally{busy=false;if(current(form))update();}
    };
  }
  async function click(button,job,results){
    if(button.dataset.extendComparison){await pickExtension(button.dataset.extendComparison);return true;}
    if(button.dataset.deleteComparison){
      const id=button.dataset.deleteComparison;
      const c=selected?.id===id?selected:results?.comparisons?.find(item=>item.id===id);
      if(c)modal('Delete comparison?',`<p>Permanently delete the <strong>${h(c.workflow_name)}</strong> comparison from ${h(new Date(c.created*1000).toLocaleString())}?</p><p>This removes its generated images, saved grid and retained checkpoint copies. Your training checkpoints stay available.</p><div class="actions end"><button data-action="close-modal" autofocus>Cancel</button><button class="danger" data-confirm-delete-comparison="${h(id)}">Delete comparison</button></div>`);
      return true;
    }
    if(button.dataset.confirmDeleteComparison){
      const id=button.dataset.confirmDeleteComparison,version=generation;
      button.disabled=true;
      try{
        await api(`/comparisons/${id}/delete`,'POST',{});
        if(button.isConnected)$('#modal').close();
        if(version===generation){leave();viewports.delete(id);await refreshResults();}
        toast('Comparison and its files deleted.');
      }finally{button.disabled=false;}
      return true;
    }
    if(button.hasAttribute('data-compare-checkpoints')){await setup(job,results);return true;}
    if(button.dataset.comparisonOpen){await open(button.dataset.comparisonOpen);return true;}
    if(button.hasAttribute('data-comparison-back')){leave();await refreshResults();return true;}
    if(button.dataset.comparisonAction&&selected){const version=generation,id=selected.id;button.disabled=true;try{const data=await api(`/comparisons/${id}/${button.dataset.comparisonAction}`,'POST',{});if(version===generation&&selected?.id===id)draw(data);}finally{button.disabled=false;}return true;}
    if(button.hasAttribute('data-comparison-rerun')&&selected){const version=generation,id=selected.id;button.disabled=true;try{const data=await api(`/comparisons/${id}/rerun`,'POST',{});if(version===generation&&selected?.id===id)await open(data.id);}finally{button.disabled=false;}return true;}
    return false;
  }
  return {click,leave,open,identity:()=>selected?.id||null,visible:()=>Boolean(selected),render:()=>{if(selected){const d=selected;selected=null;draw(d);}}};
}

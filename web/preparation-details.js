import {escapeHTML as h} from './domain.js';

const active = job => ['queued','running','stopping'].includes(job.status);
const text = (node, value) => { if(node.textContent!==value)node.textContent=value; };
function output(node, value) {
  if(node.textContent===value)return;
  const follow=node.scrollHeight-node.scrollTop-node.clientHeight<32, top=node.scrollTop;
  node.textContent=value;
  node.scrollTop=follow?node.scrollHeight:top;
}
export function imageCard(image) {
  const id=encodeURIComponent(image.id);
  return `<article class="preparation-image" data-preparation-image="${h(image.id)}"><header><button type="button" class="image-preview-trigger" data-image-preview="/api/images/${id}" aria-label="Enlarge ${h(image.name)}"><img src="/api/images/${id}/thumbnail?v=${encodeURIComponent(image.plan?.digest||image.revision||0)}" alt="${h(image.name)}" loading="lazy"></button><div><strong>${h(image.name)}</strong><p data-image-stage class="muted"></p></div></header><details data-image-details><summary>Preparation data & streams</summary><div data-caption-panel hidden><h4>Caption</h4><p data-caption></p></div><div data-observations-panel hidden><h4>Observations</h4><p data-observations></p></div><div data-warnings-panel hidden><h4>Findings</h4><p data-warnings></p></div><div data-image-stages></div><details><summary>All preparation data</summary><pre data-image-data></pre></details></details></article>`;
}

function renderStages(container, stages, current) {
  for(const {entry,index} of stages){
    let section=container.querySelector(`[data-preparation-stage="${index}"]`);
    if(!section){
      section=document.createElement('section');section.className='preparation-stage';section.dataset.preparationStage=index;
      section.innerHTML='<h4></h4><div data-requests></div>';
      container.append(section);
    }
    text(section.querySelector('h4'),entry.label+(index===current?' · Current stage':''));
    entry.requests.forEach((request,attempt)=>{
      let node=section.querySelector(`[data-request="${attempt}"]`);
      if(!node){
        node=document.createElement('div');node.className='preparation-request';node.dataset.request=attempt;
        node.innerHTML='<p class="muted" data-request-status></p><div data-thinking hidden><strong>Thinking stream</strong><pre tabindex="0" data-reasoning></pre></div><details data-response-panel hidden><summary>Model response</summary><pre tabindex="0" data-response></pre></details>';
        section.querySelector('[data-requests]').append(node);
      }
      text(node.querySelector('[data-request-status]'),`${attempt?'Attempt '+(attempt+1)+' · ':''}${request.generation_phase}`);
      node.querySelector('[data-thinking]').hidden=!request.reasoning;
      output(node.querySelector('[data-reasoning]'),request.reasoning||'');
      node.querySelector('[data-response-panel]').hidden=!request.response;
      output(node.querySelector('[data-response]'),request.response||'');
    });
  }
}

export function renderPreparation(container, record, job) {
  if(!container.querySelector('[data-preparation-status]')){
    container.innerHTML='<p data-preparation-status role="status"></p><p class="muted"><small>Temporary local record · cleared when LoRA Studio restarts. Thinking appears only when the backend exposes it.</small></p><p data-preparation-error class="muted" role="status"></p><div data-preparation-images></div><div data-shared-stages></div>';
  }
  const current=record?.stages[record.current], stage=current?.label||job.phase||job.status;
  text(container.querySelector('[data-preparation-status]'),`${job.status} · ${stage}`);
  if(!record){
    text(container.querySelector('[data-preparation-error]'),active(job)?'Waiting for preparation details…':'Temporary preparation details are unavailable after a restart.');
    return;
  }
  text(container.querySelector('[data-preparation-error]'),'');
  const stages=record.stages.map((entry,index)=>({entry,index}));
  for(const image of record.images){
    let card=[...container.querySelectorAll('[data-preparation-image]')].find(node=>node.dataset.preparationImage===image.id);
    if(!card){
      container.querySelector('[data-preparation-images]').insertAdjacentHTML('beforeend',imageCard(image));
      card=container.querySelector('[data-preparation-images]').lastElementChild;
    }
    const own=stages.filter(({entry})=>entry.image_id===image.id), isCurrent=current?.image_id===image.id;
    card.classList.toggle('current',isCurrent);
    text(card.querySelector('[data-image-stage]'),isCurrent?current.label:own.at(-1)?.entry.label||(!image.included?'Excluded':active(job)?'Waiting / already prepared':'No changes needed'));
    if(isCurrent&&container.dataset.currentImage!==image.id)card.querySelector('[data-image-details]').open=true;
    for(const [field,value] of [['caption',image.caption],['observations',image.observations],['warnings',(image.warnings||[]).join('\n')]]){
      card.querySelector(`[data-${field}-panel]`).hidden=!value;
      text(card.querySelector(`[data-${field}]`),value||'');
    }
    output(card.querySelector('[data-image-data]'),JSON.stringify(image,null,2));
    renderStages(card.querySelector('[data-image-stages]'),own,record.current);
  }
  container.dataset.currentImage=current?.image_id||'';
  renderStages(container.querySelector('[data-shared-stages]'),stages.filter(({entry})=>!entry.image_id),record.current);
}

export function watchPreparation(container, initial, {fetchDetails, isOpen, onFinished}) {
  renderPreparation(container,initial.preparation,initial.job);
  if(!active(initial.job))return;
  let revision=initial.preparation?.revision, status=initial.job.status;
  async function poll(){
    if(!container.isConnected||!isOpen())return;
    try{
      const next=await fetchDetails();
      if(!container.isConnected||!isOpen())return;
      if(next.preparation?.revision!==revision||next.job.status!==status){
        renderPreparation(container,next.preparation,next.job);
        revision=next.preparation?.revision;status=next.job.status;
      }
      text(container.querySelector('[data-preparation-error]'),'');
      if(!active(next.job)){await onFinished();return;}
    }catch{
      if(!container.isConnected||!isOpen())return;
      text(container.querySelector('[data-preparation-error]'),'Progress connection interrupted. Retrying…');
    }
    setTimeout(poll,750);
  }
  setTimeout(poll,750);
}

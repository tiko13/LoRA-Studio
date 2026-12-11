import {escapeHTML as h} from './domain.js';

export function datasetStatusNote(status, {locked=false, review=false, blocked=false}={}) {
  const {state, included=0, ready=0, attention=0}=status;
  const tone=state==='empty'?'red':state==='ready'?'green':'yellow';
  const title={empty:'No dataset yet',pending:'Dataset needs preparation',attention:'Dataset needs attention',ready:'Dataset ready'}[state];
  let message={
    empty:'Add images in Dataset to enable Prepare dataset and Create LoRA. Excluded images are not used for training.',
    pending:'Prepare dataset adds missing captions and refreshes outdated preparation. Create LoRA runs the same preparation first, then starts training.',
    attention:`${attention} image${attention===1?' needs':'s need'} review. Resolve the issues below or review the images in Dataset; manual captions stay yours.`,
    ready:'Create LoRA starts training using the current images and captions, without repeating dataset preparation. Prepare dataset checks and exports the ready dataset without training.'
  }[state];
  if (locked) message='These images and captions are saved for this run. Follow it in Dashboard or Results, or copy it to a new run to make changes.';
  else {
    if (review && state==='pending') message+=' Review-first checks must pass before training can begin.';
    if (blocked && state!=='empty' && state!=='attention') message+=' Resolve the setup issues below to enable the actions.';
  }
  return `<div class="dataset-status ${tone}" data-readiness="${h(JSON.stringify(status))}" role="status" aria-live="polite" aria-atomic="true"><span class="dataset-status-dot" aria-hidden="true"></span><div><strong>${h(title)}</strong>${included?`<span class="dataset-status-count">${ready} / ${included} images ready</span>`:''}<p>${h(message)}</p></div></div>`;
}

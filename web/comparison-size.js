import {escapeHTML as h} from './domain.js';

// Prompt Studio's native prompt-node resolution choices and input ranges.
export const aspectRatios = ['1:1 (Square)', '2:3 (Portrait Photo)', '3:2 (Photo)',
  '3:4 (Portrait Standard)', '4:3 (Standard)', '9:16 (Portrait Widescreen)',
  '16:9 (Widescreen)', '21:9 (Ultrawide)'];

export function comparisonSizeControls(draft={}) {
  const aspect=draft.aspect_ratio??(draft.width&&draft.height?'saved':aspectRatios[0]);
  return `<div class="form-grid">
    <label class="field">Aspect ratio<select name="aspect_ratio">
      <option value="" ${aspect===''?'selected':''}>Workflow default</option>
      ${draft.width&&draft.height?`<option value="saved" ${aspect==='saved'?'selected':''}>Saved size · ${h(draft.width)} × ${h(draft.height)}</option>`:''}
      ${aspectRatios.map(value=>`<option value="${h(value)}" ${aspect===value?'selected':''}>${h(value)}</option>`).join('')}
    </select></label>
    <label class="field">Megapixels<input name="megapixels" type="number" min="0.1" max="16" step="0.1" value="${h(draft.megapixels??1)}" required></label>
    <label class="field">Multiple<input name="multiple" type="number" min="8" max="128" step="4" value="${h(draft.multiple??32)}" required></label>
  </div><p class="muted" id="comparison-size-help">1 MP ≈ 1024 × 1024 at square. Dimensions round to the selected multiple.</p>`;
}

export function comparisonSizeSettings(elements, draft={}, supported=true) {
  if(!supported)return {};
  if(elements.aspect_ratio.value==='saved')return {width:draft.width,height:draft.height};
  if(!elements.aspect_ratio.value)return {};
  return {aspect_ratio:elements.aspect_ratio.value,megapixels:Number(elements.megapixels.value),multiple:Number(elements.multiple.value)};
}

export function comparisonSizeSummary(settings) {
  if(settings.aspect_ratio)return `${settings.aspect_ratio} · ${settings.megapixels} MP · multiple ${settings.multiple}`;
  return settings.width?`${settings.width} × ${settings.height}`:'Workflow resolution';
}

import test from 'node:test';
import assert from 'node:assert/strict';
import {previewMethodsPanel,createPreviewMethods} from '../web/preview-methods.js';

test('preview methods preserve current default and expose workflow as a separate checkbox',()=>{
  const html=previewMethodsPanel({training:{}},true);
  assert.match(html,/data-field="training.sample_toolkit" checked/);
  assert.doesNotMatch(html,/data-field="training.sample_workflow" checked/);
  assert.match(html,/data-field="training.sample_workflow"/);
  assert.doesNotMatch(previewMethodsPanel({training:{}},false),/data-field="training.sample_workflow"/);
});
test('workflow selection survives disconnection and escapes names and errors',()=>{
  const html=previewMethodsPanel({training:{sample_workflow:true,sample_workflow_id:'saved'}},false,
    {workflows:[{id:'saved',name:'<synthetic>'}],error:'<unavailable>'});
  assert.match(html,/value="saved" selected/);
  assert.match(html,/&lt;synthetic&gt;/);
  assert.match(html,/&lt;unavailable&gt;/);
  assert.match(html,/Connect to Prompt Studio/);
});
test('late workflow discovery does not rerender another project',async()=>{
  let project={id:'one',model:'krea2',training:{}},resolve,renders=0;
  const controller=createPreviewMethods({api:()=>new Promise(r=>resolve=r),getProject:()=>project,render:()=>renders++});
  const pending=controller.load();project={id:'two',model:'flux',training:{}};
  resolve({workflows:[]});await pending;assert.equal(renders,0);
});

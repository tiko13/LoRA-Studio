// Optional browser check. Synthetic API only; no running Studio or GPU required.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,mkdir,mkdtemp,rm} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {resolve,extname,sep} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(process.env.LORA_BROWSER_MODULE?pathToFileURL(process.env.LORA_BROWSER_MODULE).href:'playwright');
const fixture=JSON.parse(execFileSync(process.env.LORA_TEST_PYTHON||'python',['-c',
  "import json; from studio.domain import catalog, normalize_project; from studio.service import DEFAULT_SETTINGS; print(json.dumps({'catalog':catalog(),'project':normalize_project({'name':'Synthetic preview test','trigger':'synthetic'}),'settings':DEFAULT_SETTINGS}))"],{encoding:'utf8'}));
const project={...fixture.project,id:'synthetic',revision:1};
const controls={revision:1,toolkit:true,workflow:false,settings:{}};
const run={id:'synthetic-run',kind:'train',status:'running',created:1};
const detail=()=>({project,jobs:[],images:[],preflight:{errors:[],warnings:[]},automatic_preflight:{errors:[],warnings:[]},intent_digest:'synthetic'});
const server=createServer(async(req,res)=>{
  try{
    const pathname=new URL(req.url,'http://localhost').pathname;
    const path=resolve('web','.'+(pathname==='/'?'/index.html':pathname));
    if(!path.startsWith(resolve('web')+sep))throw Error('Invalid path');
    res.writeHead(200,{'Content-Type':{'.js':'text/javascript','.html':'text/html','.css':'text/css','.svg':'image/svg+xml'}[extname(path)]||'application/octet-stream'});
    res.end(await readFile(path));
  }catch{res.writeHead(404);res.end();}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const artifacts=resolve('internal-tests/artifacts/workflow-previews-browser');
await mkdir(artifacts,{recursive:true});
const profile=await mkdtemp(resolve(artifacts,'profile-'));
let browser;
try{
  browser=await chromium.launchPersistentContext(profile,{channel:'msedge',headless:true});
  const page=await browser.newPage(),errors=[];
  await page.setViewportSize({width:1440,height:1100});
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/api/**',async route=>{
    const request=route.request(),path=new URL(request.url()).pathname.slice(4);
    const send=value=>route.fulfill({json:structuredClone(value)});
    if(path==='/bootstrap')return send({catalog:fixture.catalog,projects:[project],settings:{...fixture.settings,integration:'promptstudio',settings_revision:1},onboarding:{disposition:'ready'}});
    if(path==='/projects/synthetic'){
      if(request.method()==='PUT')Object.assign(project,request.postDataJSON(),{revision:project.revision+1});
      return send(request.method()==='PUT'?project:detail());
    }
    if(path.endsWith('/preview-workflows'))return send({workflows:[{id:'synthetic-workflow',name:'Synthetic Create workflow',
      comparison_loras:[{id:'3'}],comparison_samplers:['4'],comparison_resolution:true,
      snapshot:{output:{'4':{class_type:'KCPP_PromptStudioSampler'}}}}]});
    if(path.endsWith('/preview-controls')){
      const value=request.postDataJSON();
      assert.equal(value.revision,controls.revision);
      Object.assign(controls,value,{revision:controls.revision+1});return send(controls);
    }
    if(path.endsWith('/monitor'))return send({job:run,status:'running',step:25,total:100,progress:25,
      config:{config:{process:[{model:{arch:'krea2'}}]}},preview_controls:controls,workflow_available:true,
      capabilities:{},control:{},dataset:{},hardware:{},points:[],hardware_history:[],events:[],files:[],
      log_tail:'',saved_step:25,checkpoints:[],samples:[{path:'output/samples/raw_000000025_0.jpg'},
        {path:'output/samples/ps-synthetic-0_000000025_0.png'}]});
    if(path.endsWith('/sample-prompts'))return send({prompts:[],note:'Synthetic preview prompts'});
    if(path==='/activity')return send({jobs:[]});
    if(path==='/presets')return send({presets:[]});
    return send({});
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/?project=synthetic&tab=training`);
  await page.locator('[data-tab="training"]').click();
  await page.locator('#create-options > summary').click();
  await page.getByText('Adjust training settings', {exact:true}).click();
  const field=key=>page.locator(`[data-field="training.${key}"]`);
  await field('lr').fill('0.0003');
  await field('krea_timestep_type').selectOption('linear');
  await field('weight_decay').fill('0');
  await field('optimizer').selectOption('prodigy');
  assert.equal(await field('prodigy_multiplier').inputValue(),'1');
  await field('prodigy_multiplier').fill('0.5');
  await page.waitForFunction(()=>document.querySelector('#save-state')?.textContent==='All changes saved');
  await page.reload();
  assert.equal(await field('prodigy_multiplier').inputValue(),'0.5');
  assert.equal(await field('krea_timestep_type').inputValue(),'linear');
  assert.equal(await field('weight_decay').inputValue(),'0');
  await field('optimizer').selectOption('adamw8bit');
  assert.equal(await field('lr').inputValue(),'0.0003');
  await page.locator('[data-field="sample_prompt_mode"]').selectOption('optimizer_check');
  await page.waitForFunction(()=>document.querySelector('#save-state')?.textContent==='All changes saved');
  assert.equal(project.sample_prompt_mode,'optimizer_check');
  const native=page.locator('[data-field="training.sample_toolkit"]'),workflow=page.locator('[data-field="training.sample_workflow"]');
  await native.waitFor();assert.equal(await native.isChecked(),true);assert.equal(await workflow.isChecked(),false);
  await workflow.check();
  const select=page.locator('[data-field="training.sample_workflow_id"]');
  await page.locator('option[value="synthetic-workflow"]').waitFor({state:'attached'});
  await select.selectOption('synthetic-workflow');
  await page.waitForFunction(()=>document.querySelector('#save-state')?.textContent==='All changes saved');
  await native.uncheck();
  await page.waitForFunction(()=>document.querySelector('#save-state')?.textContent==='All changes saved');
  await page.reload();await select.waitFor();
  assert.equal(await native.isChecked(),false);assert.equal(await workflow.isChecked(),true);
  assert.equal(await select.inputValue(),'synthetic-workflow');
  await page.getByRole('button',{name:'Workflow settings…'}).click();
  await page.locator('dialog[open] [name=strength]').fill('0.75');
  await page.getByRole('button',{name:'Save settings',exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector('dialog[open]'));
  assert.equal(project.training.sample_workflow_settings.strength,.75);
  await page.screenshot({path:resolve(artifacts,'workflow-selected.png'),fullPage:true});
  await workflow.uncheck();
  assert.match(await page.locator('.preview-methods').textContent(),/No preview method selected/);
  await workflow.check();await select.waitFor();assert.equal(await select.inputValue(),'synthetic-workflow');
  await page.waitForFunction(()=>document.querySelector('#save-state')?.textContent==='All changes saved');
  project.preparation_lock={started:true,job:'synthetic-run'};
  await page.reload();await native.waitFor();
  assert.equal(await native.isDisabled(),true);assert.equal(await workflow.isDisabled(),true);assert.equal(await select.isDisabled(),true);
  await page.goto(`http://127.0.0.1:${server.address().port}/monitor.html?job=synthetic-run`);
  const raw=page.locator('#sample-toolkit'),workflowToggle=page.locator('#sample-workflow');
  await raw.waitFor();assert.equal(await raw.isChecked(),true);assert.equal(await workflowToggle.isChecked(),false);
  await workflowToggle.click();
  await page.locator('dialog[open] [name=strength]').fill('0.5');
  await page.getByRole('button',{name:'Save settings',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#sample-workflow').checked);
  assert.equal(controls.settings.strength,.5);
  await Promise.all([page.waitForResponse(r=>r.url().endsWith('/preview-controls')),raw.uncheck()]);
  await page.reload();await raw.waitFor();
  assert.equal(await raw.isChecked(),false);assert.equal(await workflowToggle.isChecked(),true);
  await workflowToggle.uncheck();await workflowToggle.check();
  assert.equal(controls.settings.strength,.5);
  assert.equal(await page.locator('#sample-grid article').count(),2);
  assert.deepEqual(errors,[]);
  console.log('PASS: preview checkbox defaults, workflow discovery, independent methods, save/reload, retained workflow and preparation lock.');
}finally{
  await browser?.close();await new Promise(r=>server.close(r));
  if(profile.startsWith(artifacts+sep))await rm(profile,{recursive:true,force:true});
}

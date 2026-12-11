// Optional browser regression: LORA_BROWSER_MODULE can point to an installed playwright module.
// Uses synthetic API responses only; never connects to a running Studio or LLM.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,mkdir,mkdtemp,rm} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {resolve,extname} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(process.env.LORA_BROWSER_MODULE?pathToFileURL(process.env.LORA_BROWSER_MODULE).href:'playwright');
const fixture=JSON.parse(execFileSync(process.env.LORA_TEST_PYTHON||'python',['-c',
  "import json; from studio.domain import catalog, normalize_project; from studio.service import DEFAULT_SETTINGS; print(json.dumps({'catalog':catalog(),'project':normalize_project({'name':'Synthetic LoRA','trigger':'synthetic'}),'settings':DEFAULT_SETTINGS}))"],{encoding:'utf8'}));
const projects=['alpha','beta'].map(id=>({...structuredClone(fixture.project),id,name:id,revision:1}));
const jobs=[{id:'prep-alpha',project:'alpha',kind:'prepare',status:'running',phase:'Reading images',observed:1,completed:0,total:10,created:1,messages:[]}];
const detail=id=>({project:projects.find(p=>p.id===id),jobs:jobs.filter(j=>j.project===id),images:[],preflight:{errors:[],warnings:[]},automatic_preflight:{errors:[],warnings:[]},intent_digest:'synthetic'});
const server=createServer(async(req,res)=>{
  try{
    const pathname=new URL(req.url,'http://localhost').pathname;
    const path=resolve('web','.'+(pathname==='/'?'/index.html':pathname));
    if(!path.startsWith(resolve('web')+'/')&&!path.startsWith(resolve('web')+'\\'))throw Error('Invalid path');
    const type={'.js':'text/javascript','.html':'text/html','.css':'text/css','.svg':'image/svg+xml'}[extname(path)]||'application/octet-stream';
    res.writeHead(200,{'Content-Type':type});res.end(await readFile(path));
  }catch{res.writeHead(404);res.end();}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
let browser;
const artifacts=resolve('internal-tests/artifacts/navigation');
await mkdir(artifacts,{recursive:true});
const profile=await mkdtemp(resolve(artifacts,'profile-'));
try{
  browser=await chromium.launchPersistentContext(profile,{channel:'msedge',headless:true});
  const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
  let delayProject=null,releaseProject=null,releasePrepare=null,prepareStarted=false,delayedArrived=false;
  await page.route('**/api/**',async route=>{
    const req=route.request(),path=new URL(req.url()).pathname.slice(4),method=req.method();
    const send=value=>route.fulfill({json:structuredClone(value)});
    if(path==='/bootstrap')return send({catalog:fixture.catalog,projects,settings:{...fixture.settings,settings_revision:1},onboarding:{disposition:'ready'}});
    // Deliberately mimic an already-running older server, whose activity omits preparation.
    if(path==='/activity')return send({jobs:[]});
    if(path==='/presets')return send({presets:[]});
    if(path.endsWith('/sample-prompts'))return send({prompts:[],note:'Synthetic preview suite'});
    if(path.endsWith('/prepare')){
      prepareStarted=true;await new Promise(r=>releasePrepare=r);
      const job={...jobs[0],id:'prep-later',created:2};jobs.push(job);return send(job);
    }
    const match=path.match(/^\/projects\/(alpha|beta)$/);
    if(match){
      const id=match[1];
      if(method==='PUT'){const value=req.postDataJSON();Object.assign(projects.find(p=>p.id===id),value,{revision:value.revision+1});return send(projects.find(p=>p.id===id));}
      const snapshot=structuredClone(detail(id));
      if(delayProject===id){delayProject=null;delayedArrived=true;await new Promise(r=>releaseProject=r);}
      return send(snapshot);
    }
    if(path==='/connection/status')return send({});
    if(path==='/toolkit/update')return send({settings_revision:1});
    return send({});
  });
  const wait=async predicate=>{for(let i=0;i<100;i++){if(await predicate())return;await new Promise(r=>setTimeout(r,50));}throw Error('Condition timed out');};
  const selected=async id=>assert.equal(await page.locator('#project-title').textContent(),id);
  const project=async id=>{await page.locator(`[data-project="${id}"]`).click();await wait(async()=>await page.locator('#project-title').textContent()===id);};
  const tab=async name=>{await page.locator(`[data-tab="${name}"]`).click();await wait(async()=>await page.locator(`[data-tab="${name}"]`).getAttribute('class')==='active');};
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await wait(async()=>await page.locator('#content').textContent().then(s=>s.includes('Runs & activity')));
  await wait(async()=>await page.locator('[data-activity-project="alpha"]').count()>0);
  await project('beta');await tab('setup');
  await project('alpha');assert.match(await page.locator('#content').textContent(),/1 \/ 10/);
  jobs[0].observed=4;
  await wait(async()=>await page.locator('#content').textContent().then(s=>s.includes('4 / 10')));
  await tab('dataset');await page.locator('#dataset-options > summary').click();
  await project('beta');await project('alpha');
  assert.equal(await page.locator('#dataset-options').getAttribute('open'),'');
  await page.reload();await wait(async()=>await page.locator('#dataset-options').count()>0);
  assert.equal(await page.locator('#dataset-options').getAttribute('open'),'');
  await tab('training');await page.locator('[data-action="prepare"]').first().click();
  await wait(()=>prepareStarted);await project('beta');releasePrepare();
  await wait(async()=>await page.locator('#training-activity').textContent().then(s=>(s.match(/Dataset preparation/g)||[]).length===2));
  await selected('beta');assert.equal(await page.locator('[data-tab="setup"]').getAttribute('class'),'active');
  await page.locator('[data-activity-project="alpha"]').first().click();
  await wait(async()=>await page.locator('#content').textContent().then(s=>s.includes('Runs & activity')));
  await project('beta');delayProject='alpha';
  await page.locator('[data-project="alpha"]').click();await wait(()=>delayedArrived);
  await page.locator('[data-project="beta"]').click();await selected('beta');releaseProject();
  await page.waitForTimeout(150);await selected('beta');
  await project('alpha');await tab('training');
  await page.locator('#create-options > summary').click();
  await page.locator('[data-field="sample_prompt_mode"]').selectOption('manual');
  await page.locator('[data-field="sample_prompts"]').fill('synthetic unsaved text');
  await page.waitForTimeout(3000);
  assert.equal(await page.locator('[data-field="sample_prompts"]').inputValue(),'synthetic unsaved text');
  assert.equal(await page.locator('[data-field="sample_prompts"]').evaluate(el=>el===document.activeElement),true);
  await project('beta');await project('alpha');
  assert.equal(await page.locator('[data-field="sample_prompts"]').inputValue(),'synthetic unsaved text');
  // A slow refresh must not overwrite an edit saved after that refresh began.
  delayedArrived=false;delayProject='alpha';
  await wait(()=>delayedArrived);
  await page.locator('[data-field="sample_prompts"]').fill('synthetic newer saved text');
  await wait(()=>projects[0].sample_prompts==='synthetic newer saved text');
  releaseProject();await page.waitForTimeout(200);
  await page.getByText('Adjust training settings',{exact:true}).click();
  await page.locator('[data-field="training.steps"]').fill('200');
  await wait(()=>projects[0].training.steps===200);
  assert.equal(projects[0].sample_prompts,'synthetic newer saved text');
  await project('beta');await project('alpha');
  assert.equal(await page.locator('[data-field="sample_prompts"]').inputValue(),'synthetic newer saved text');
  // The same race while reselecting the current project also preserves the new revision.
  delayedArrived=false;delayProject='alpha';
  await page.locator('[data-project="alpha"]').click();await wait(()=>delayedArrived);
  await page.locator('[data-field="sample_prompts"]').fill('synthetic edit during navigation');
  releaseProject();await wait(()=>projects[0].sample_prompts==='synthetic edit during navigation');
  await page.waitForTimeout(200);
  assert.equal(await page.locator('[data-field="sample_prompts"]').inputValue(),'synthetic edit during navigation');
  jobs.forEach(j=>{j.status='complete';j.completed=10;j.phase='Dataset prepared';});
  await tab('runs');await wait(async()=>await page.locator('#content').textContent().then(s=>s.includes('complete')));
  await page.locator('#connections').click();
  await page.locator('#settings-form [name="toolkit_path"]').fill('synthetic unsaved toolkit path');
  await page.locator('[data-action="close-modal"]').click();
  await project('beta');await page.locator('#connections').click();
  assert.equal(await page.locator('#settings-form [name="toolkit_path"]').inputValue(),'synthetic unsaved toolkit path');
  await page.locator('[data-action="discard-settings-draft"]').click();
  assert.equal(await page.locator('#settings-form [name="toolkit_path"]').inputValue(),fixture.settings.toolkit_path);
  await page.locator('[data-action="close-modal"]').click();
  const run={id:'train-alpha',project:'alpha',kind:'train',status:'complete',created:0,messages:[]};jobs.push(run);
  const comparison={id:'comparison-alpha',job:run.id,status:'running',workflow_name:'Synthetic comparison',created:1,
    settings:{strength:1,seeds:[42],prompt:'Synthetic prompt',models:{}},columns:[{label:'Final'}],cells:[{id:'cell',column:0,seed:42,status:'running',images:[]}]};
  let releaseComparison,comparisonRequested=false;
  await page.route('**/api/jobs/train-alpha/results',route=>route.fulfill({json:{job:run,checkpoints:[],other_previews:[],comparisons:[comparison]}}));
  await page.route('**/api/comparisons/comparison-alpha',route=>route.fulfill({json:comparison}));
  await page.route('**/api/comparisons/comparison-alpha/stop',async route=>{
    comparisonRequested=true;await new Promise(r=>releaseComparison=r);await route.fulfill({json:{...comparison,status:'stopped'}});
  });
  await project('alpha');await tab('results');
  await page.locator('[data-comparison-open]').click();
  await page.locator('.comparison-view').waitFor();
  await project('beta');await project('alpha');await page.locator('.comparison-view').waitFor();
  await tab('dataset');await tab('results');await page.locator('.comparison-view').waitFor();
  await page.locator('[data-comparison-action="stop"]').click();await wait(()=>comparisonRequested);
  await project('beta');releaseComparison();await page.waitForTimeout(200);
  assert.equal(await page.locator('.comparison-view').count(),0);await selected('beta');
  assert.deepEqual(errors,[]);
  console.log('PASS: preparation progress, older-server fallback, project and reload restoration, completion, delayed launch/refresh, rapid switching, retained form focus/settings drafts, and comparison restoration/response ownership.');
}finally{await browser?.close();await new Promise(r=>server.close(r));if(profile.startsWith(artifacts+'\\')||profile.startsWith(artifacts+'/'))await rm(profile,{recursive:true,force:true});}

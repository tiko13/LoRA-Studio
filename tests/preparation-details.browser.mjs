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
const artifacts=resolve('internal-tests/artifacts/preparation-browser');
await mkdir(artifacts,{recursive:true});
const profile=await mkdtemp(resolve(artifacts,'profile-'));
try{
  browser=await chromium.launchPersistentContext(profile,{channel:'msedge',headless:true});
  const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/api/**',route=>{
    const path=new URL(route.request().url()).pathname.slice(4);
    const send=value=>route.fulfill({json:structuredClone(value)});
    if(path==='/bootstrap')return send({catalog:fixture.catalog,projects,settings:{...fixture.settings,settings_revision:1},onboarding:{disposition:'ready'}});
    if(path==='/activity')return send({scope:'all',jobs});
    if(path==='/presets')return send({presets:[]});
    if(path.endsWith('/sample-prompts'))return send({prompts:[]});
    if(path.startsWith('/projects/'))return send(detail(path.split('/')[2]));
    return send({});
  });
  const wait=async predicate=>{for(let i=0;i<100;i++){if(await predicate())return;await new Promise(r=>setTimeout(r,50));}throw Error('Condition timed out');};
  // Preparation details retain every image and update streams without rebuilding controls.
  const prepJob=jobs[0];prepJob.status='running';
  const record={revision:1,current:0,images:[
    {id:'image-one',name:'first synthetic.png',included:true,caption:'synthetic caption',observations:'A square',warnings:[]},
    {id:'image-two',name:'second synthetic.png',included:true,caption:'',warnings:[]}
  ],stages:[{label:'Reading image',image_id:'image-one',requests:[{reasoning:'Synthetic thinking',response:'',generation_phase:'Thinking'}]}]};
  let prepPolls=0;
  await page.route('**/api/jobs/prep-alpha',route=>route.fulfill({json:{job:prepJob,files:[],preparation:record}}));
  await page.route('**/api/jobs/prep-alpha/preparation',route=>{prepPolls++;return route.fulfill({json:{job:prepJob,preparation:record}});});
  await page.route('**/api/images/**',route=>route.fulfill({contentType:'image/svg+xml',body:'<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120"><rect width="160" height="120" fill="#8d73ff"/><circle cx="80" cy="60" r="30" fill="#f3f4f8"/></svg>'}));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.locator('[data-project="alpha"]').click();
  await page.locator('[data-tab="runs"]').click();
  await page.locator('#content [data-job="prep-alpha"]').click();
  const cards=page.locator('[data-preparation-image]');
  await cards.nth(1).waitFor();assert.equal(await cards.count(),2);
  await wait(async()=>await cards.first().locator('img').evaluate(img=>img.complete&&img.naturalWidth>0));
  assert.equal(await cards.first().locator('[data-image-details]').getAttribute('open'),'');
  assert.equal(await cards.first().locator('[data-reasoning]').textContent(),'Synthetic thinking');
  await cards.first().locator('pre[data-reasoning]').focus();
  record.stages[0].requests[0].reasoning+=' <script>literal text</script>';record.revision++;
  await wait(async()=>await cards.first().locator('[data-reasoning]').textContent().then(s=>s.includes('literal text')));
  assert.equal(await page.locator('#preparation-details script').count(),0);
  assert.equal(await cards.first().locator('[data-reasoning]').evaluate(node=>document.activeElement===node),true);
  await cards.first().locator('[data-image-preview]').click();await page.locator('.image-lightbox').waitFor();
  await page.locator('.image-lightbox button').click();
  record.stages[0].requests[0].response='Finished first response';
  record.stages[0].requests[0].generation_phase='Response complete';
  record.stages.push({label:'Preparing caption text',image_id:'image-two',requests:[]});record.current=1;record.revision++;
  await wait(async()=>await cards.nth(1).getAttribute('class').then(s=>s.includes('current')));
  assert.match(await cards.first().textContent(),/Synthetic thinking/);
  assert.equal(await cards.nth(1).locator('[data-thinking]').count(),0);
  await page.screenshot({path:resolve(artifacts,'preparation-details.png'),fullPage:true});
  prepJob.status='complete';prepJob.phase='Dataset prepared';record.current=null;record.revision++;
  await wait(async()=>await page.locator('[data-preparation-status]').textContent().then(s=>s.includes('complete')));
  await page.locator('[data-action="close-modal"]').click();await page.waitForTimeout(900);
  const stoppedPolls=prepPolls;await page.waitForTimeout(1000);assert.equal(prepPolls,stoppedPolls);
  await page.locator('#content [data-job="prep-alpha"]').click();await cards.nth(1).waitFor();assert.equal(await cards.count(),2);
  await page.locator('[data-action="close-modal"]').click();
  await page.route('**/api/jobs/prep-alpha',route=>route.fulfill({json:{job:prepJob,files:[],preparation:null}}));
  await page.locator('#content [data-job="prep-alpha"]').click();
  await wait(async()=>await page.locator('#preparation-details').textContent().then(s=>s.includes('unavailable after a restart')));
  await page.locator('[data-action="close-modal"]').click();
  assert.deepEqual(errors,[]);
  console.log('PASS: preparation thumbnails, live stream updates, escaped output, focus retention, image preview, all-image history, nonstream fallback, completion, reopen and cache-expiry state.');
}finally{await browser?.close();await new Promise(r=>server.close(r));if(profile.startsWith(artifacts+'\\')||profile.startsWith(artifacts+'/'))await rm(profile,{recursive:true,force:true});}

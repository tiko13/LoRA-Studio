import test from 'node:test';
import assert from 'node:assert/strict';
import {workspaceState} from '../web/workspace-state.js';
import {activityCards,projectTrainingBadge} from '../web/activity.js';

test('project navigation restores independent screens and survives reload',()=>{
  const data=new Map(),storage={getItem:key=>data.get(key),setItem:(key,value)=>data.set(key,value),removeItem:key=>data.delete(key)};
  const views=workspaceState(storage);
  views.write('a',{tab:'runs',screens:{runs:{scroll:120,details:[true]}}});
  views.write('b',{tab:'dataset',datasetFilter:'drafts'});
  views.write('a',{resultsJob:'run-a'});
  const reloaded=workspaceState(storage);
  assert.equal(reloaded.read('a').tab,'runs');
  assert.equal(reloaded.read('a').screens.runs.scroll,120);
  assert.equal(reloaded.read('b').datasetFilter,'drafts');
  reloaded.remove('a');assert.deepEqual(workspaceState(storage).read('a'),{});
});

test('navigation still works when browser storage is unavailable or corrupt',()=>{
  const views=workspaceState({getItem:()=>'{bad',setItem:()=>{throw Error('Quota');}});
  assert.deepEqual(views.read('a'),{});
  views.write('a',{tab:'runs'});assert.equal(views.read('a').tab,'runs');
});

test('all active job kinds stay reachable, including stopping and observed-image progress',()=>{
  for(const kind of ['prepare','caption','verify','detect','objects','export','preview_prompts']){
    const job={id:'job',project:'a',kind,status:'running',phase:'Reading images',observed:3,completed:0,total:8};
    const html=activityCards([job],[{id:'a',name:'<Example>'}]);
    assert.match(html,/data-activity-project="a"/);
    assert.match(html,/value="3" max="8"/);
    assert.match(html,/&lt;Example&gt;/);
    assert.match(projectTrainingBadge([job],'a'),/running/);
    assert.match(activityCards([{...job,status:'stopping'}],[]),/Open activity/);
    assert.equal(activityCards([{...job,status:'complete'}],[]),'');
  }
});

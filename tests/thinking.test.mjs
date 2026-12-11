import test from 'node:test';
import assert from 'node:assert/strict';
import {llmSettings,captureLlm,llmFields} from '../web/llm-settings.js';

test('Prompt Studio Thinking is separate and uses discovered profile options',()=>{
  const html=llmSettings({integration:'promptstudio',llm_thinking_mode:'Instruct Low'},
    {thinking:{modes:['High','Disabled','Instruct Low'],default:'High'}});
  assert.match(html,/Thinking<select data-llm-field name="llm_thinking_mode"/);
  assert.match(html,/<option value="Instruct Low" selected>/);
  assert.match(html,/<option value="Disabled" >Off<\/option>/);
  assert.doesNotMatch(html,/value="Medium"|data-llm-profile /);
  assert.ok(llmFields.includes('llm_thinking_mode'));
});

test('unavailable and loading profiles preserve the selected override',()=>{
  for(const thinking of [null,{note:'Offline'},{modes:['Low'],default:'Low'}]) {
    const html=llmSettings({integration:'promptstudio',llm_thinking_mode:'High'},{thinking});
    assert.match(html,/<option value="High" selected>/);
  }
});

test('standalone Thinking stays outside advanced settings and captures separately',()=>{
  const draft={integration:'standalone',llm_provider:'ollama',llm_profiles:{ollama:{thinking_mode:'High',thinking_modes:['High'],instruct_modes:['Disabled']}}};
  const html=llmSettings(draft);
  assert.ok(html.indexOf('name="llm_thinking_mode"')<html.indexOf('<details'));
  const input={name:'llm_thinking_mode',value:'Disabled',type:'select-one'};
  captureLlm({querySelector:()=>null,querySelectorAll:s=>s==='[data-llm-field]'?[input]:[]},draft);
  assert.equal(draft.llm_thinking_mode,'Disabled');
  assert.equal(draft.llm_profiles.ollama.thinking_mode,'High');
});

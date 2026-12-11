// Independent polling keeps update progress responsive even while LLM probes wait.
export function toolkitUpdateMonitor({api,getSettings,onChange,toast}) {
  let snapshot=null,pending=false,submitting=false,last=0;
  const button=document.querySelector('#update-toolkit'),check=document.querySelector('#check-toolkit-update');
  const progress=document.querySelector('#toolkit-update-progress');
  function render() {
    const current=snapshot?.settings_revision===getSettings()?.settings_revision?snapshot:null;
    const busy=['queued','running'].includes(current?.job?.status);
    button.hidden=!current?.can_update&&!busy;
    button.disabled=busy||submitting||current?.checking;
    button.textContent=busy?'Updating…':['failed','interrupted'].includes(current?.job?.status)?'Retry update':'Update AI Toolkit';
    progress.hidden=!busy;
    check.disabled=busy||pending||submitting||current?.checking;
    check.textContent=current?.checking?'Checking updates…':'Check for updates';
    onChange();
  }
  async function refresh(force=false) {
    if(pending||!getSettings())return;
    const revision=getSettings().settings_revision;
    pending=true;render();
    try {
      const response=await api(force?'/toolkit/update/check':'/toolkit/update',force?'POST':'GET',force?{}:undefined);
      if(revision===getSettings().settings_revision&&response.settings_revision===revision) snapshot=response;
    } catch(e) {
      if(revision===getSettings().settings_revision) snapshot={settings_revision:revision,message:'Update status unavailable. Retrying automatically.'};
      if(force)toast(e.message,true);
    } finally {pending=false;last=Date.now();render();}
  }
  check.addEventListener('click',()=>refresh(true));
  button.addEventListener('click',async()=>{
    if(submitting)return;
    if(snapshot?.settings_revision!==getSettings()?.settings_revision){await refresh();return;}
    submitting=true;render();
    try {
      snapshot=await api('/toolkit/update','POST',{settings_revision:snapshot.settings_revision});
    } catch(e) {toast(e.message,true);}
    finally {submitting=false;render();}
  });
  setInterval(()=>{
    if(document.hidden)return;
    const busy=['queued','running'].includes(snapshot?.job?.status)||snapshot?.checking;
    if(Date.now()-last>(busy?1500:15000))refresh();
  },1000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
  return {refresh,get snapshot(){return snapshot?.settings_revision===getSettings()?.settings_revision?snapshot:null;}};
}

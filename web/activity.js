import {escapeHTML as h} from './domain.js';

export const activeJob = job => ['queued','running','stopping','paused'].includes(job.status);
export const jobName = job => ({prepare:'Dataset preparation',caption:'Vision captioning',verify:'Visual checks',detect:'Person count check',objects:'Object selection',export:'Training bundle',preview_prompts:'Preview prompt generation',train:'LoRA training'}[job.kind] || 'Background job');
export function jobProgress(job) {
  const value=job.phase==='Reading images'?job.observed:job.completed;
  return Number.isFinite(job.total)&&job.total>0&&Number.isFinite(value)
    ? `<span class="training-step-progress"><span>${h(job.phase||'Processing')} · ${h(value)} / ${h(job.total)}</span><progress value="${Math.min(value,job.total)}" max="${job.total}" aria-label="${h(jobName(job))}"></progress></span>`
    : `<small>${h(job.phase||job.status)}</small>`;
}

export function trainingLabel(job) {
  if(job.status==='paused')return 'Training paused';
  if(job.status==='stopping')return 'Stopping training';
  if(job.status==='queued')return 'Training queued';
  if(job.status==='running')return job.pid&&job.phase==='Training'?'LoRA in training':'Preparing for training';
  return '';
}
export function visibleTraining(jobs) {
  return jobs.filter(j=>j.kind==='train'&&trainingLabel(j)).sort((a,b)=>
    Number(a.status==='paused')-Number(b.status==='paused')||b.created-a.created);
}
export function projectTrainingBadge(jobs, project) {
  const preparation=jobs.filter(j=>j.project===project&&j.kind!=='train'&&activeJob(j)).sort((a,b)=>b.created-a.created)[0];
  if(preparation)return `<span class="project-training-badge">${h(jobName(preparation))} · ${h(preparation.status)}</span>`;
  const runs=jobs.filter(j=>j.kind==='train'&&j.project===project);
  const active=visibleTraining(runs)[0];
  if(active)return `<span class="project-training-badge">${h(trainingLabel(active))}</span>`;
  const latest=runs.sort((a,b)=>b.created-a.created)[0];
  return latest?.status==='complete'?'<span class="project-training-badge complete">✓ Training complete</span>':'';
}
function stepProgress(job, progress) {
  if(job.status!=='running'||!job.pid||job.phase!=='Training')return '';
  if(!Number.isFinite(progress?.step)||progress.step<0||!Number.isFinite(progress?.total)||progress.total<=0)return '<small>Waiting for step progress…</small>';
  const step=Math.min(progress.step,progress.total),percent=100*step/progress.total;
  return `<span class="training-step-progress"><span>Step ${h(step.toLocaleString())} / ${h(progress.total.toLocaleString())} · ${h(percent.toLocaleString(undefined,{maximumFractionDigits:1}))}%</span><progress value="${step}" max="${progress.total}" aria-label="Training steps"></progress></span>`;
}
export function activityCards(jobs, projects, progressByJob=new Map()) {
  return jobs.filter(activeJob).sort((a,b)=>Number(a.status==='paused')-Number(b.status==='paused')||b.created-a.created).map(j=>`<button class="training-activity-card ${j.status==='paused'?'paused':''}" ${j.kind==='train'?`data-dashboard-job="${h(j.id)}" data-dashboard-project="${h(j.project)}"`:`data-activity-project="${h(j.project)}"`}><span class="training-activity-label">${h(j.kind==='train'?trainingLabel(j):jobName(j))}</span><strong>${h(projects.find(p=>p.id===j.project)?.name||'LoRA project')}</strong>${j.kind==='train'&&j.pid&&j.phase==='Training'?stepProgress(j,progressByJob.get(j.id)):jobProgress(j)}<small>${j.kind==='train'?'Open dashboard':'Open activity'} →</small></button>`).join('');
}

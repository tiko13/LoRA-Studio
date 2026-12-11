"""Coordinate Prompt Studio submissions with an owned, checkpointed trainer."""
import re
import threading
import time

from .integrations import local_url, request
from .monitoring import read_json, write_json
from .processes import running
from .store import Conflict


ACTIVE = {'running', 'queued', 'stopping', 'interrupted'}


class GenerationHandoff:
    def __init__(self, service, *, announce=False):
        self.service = service
        self.path = service.store.root / 'generation-handoff.json'
        self.state = read_json(self.path, {'tickets': {}, 'resume': None})
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.owns_slot = bool(self.state.get('draining') and service.job_lock.acquire(blocking=False))
        self.announce = announce
        self.announced_active = False
        self.last_announcement = 0
        if self.state['resume'] or self.state['tickets']:
            # The previous owner may have exited after confirming an optimizer
            # save but before the monitor promoted cancelled to paused.
            service.monitor
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=5)
        if self.announced_active and not self.active() and not self.state['resume']:
            self.announce_training(False)

    def active(self):
        return next((j for j in self.service.store.items('jobs')
                     if j['kind'] == 'train' and j['status'] in ACTIVE), None)

    def control(self, job):
        return read_json(self.service.store.root / 'runs' / job['id'] / 'monitor-control.json')

    def status(self):
        with self.lock:
            job = self.active()
            if not job and self.state['resume']:
                job = self.service.store.item('jobs', self.state['resume'])
            if not job:
                return {'job': None}
            control = self.control(job)
            can_pause = bool(job.get('pid') and job.get('phase') == 'Training' and job['status'] == 'running'
                             and control.get('action') not in {'cancel', 'pause'}
                             and (not job.get('reconnected') or
                                  (self.service.store.root / 'runs' / job['id'] / 'toolkit-control.sqlite3').exists()))
            return {'job': job['id'], 'can_pause': can_pause or self.state['resume'] == job['id']}

    def action(self, action, data):
        token = data.get('ticket')
        if not isinstance(token, str) or not re.fullmatch('[a-f0-9]{32}', token):
            raise ValueError('Invalid generation ticket')
        with self.lock:
            tickets = self.state['tickets']
            ticket = tickets.get(token)
            if action == 'finish':
                if ticket:
                    del tickets[token]
                    write_json(self.path, self.state)
                return {'finished': True}
            if action == 'begin' and not ticket:
                mode = data.get('mode')
                if mode not in {'pause', 'queue'}:
                    raise ValueError('Choose a generation action')
                status = self.status()
                job_id = data.get('job')
                if not isinstance(job_id, str) or not job_id:
                    raise ValueError('Select an active training run')
                if not status['job']:
                    previous = self.service.store.item('jobs', job_id)
                    if previous['kind'] == 'train' and previous['status'] == 'complete':
                        status = {'job': job_id, 'can_pause': False}
                        mode = 'queue'
                if job_id != status['job'] or not job_id:
                    raise Conflict('Training changed. Click Generate again.')
                endpoint = local_url(data.get('endpoint') or self.service.settings()['prompt_studio_url'])
                if not tickets and not self.state['resume'] and not self.state.get('draining'):
                    self.state['endpoint'] = endpoint
                elif self.state.get('endpoint') != endpoint:
                    raise Conflict('Another Prompt Studio instance owns this training handoff.')
                if mode == 'pause' and self.state['resume'] != status['job']:
                    if self.state['resume']:
                        raise Conflict('Another trainer is waiting to resume after generation.')
                    if not status['can_pause']:
                        raise Conflict('Training cannot pause in its current state.')
                    self.service.monitor.action(status['job'], 'pause', {'generation_handoff': True})
                    self.state['resume'] = status['job']
                ticket = tickets[token] = {'job': status['job'], 'mode': mode, 'ready': False,
                                           'expires': time.time() + 180}
                write_json(self.path, self.state)
            if action not in {'begin', 'pulse'} or not ticket:
                raise Conflict('The generation request expired. Click Generate again.')
            job = self.service.store.item('jobs', ticket['job'])
            status = job['status']
            control = self.control(job)
            if status in {'failed', 'interrupted'} or (status == 'cancelled' and
                    not (control.get('action') == 'pause' and control.get('checkpoint_confirmed') is not None)):
                raise Conflict('Training stopped without completing. Review the run before generating.')
            if ticket['mode'] == 'pause' and status != 'complete' and not control.get('generation_handoff'):
                raise Conflict('The training pause was withdrawn. Click Generate again.')
            eligible = status == 'complete' or (ticket['mode'] == 'pause' and status == 'paused')
            if eligible and job.get('pid') and running(job['pid']):
                eligible = False
            if eligible and not self.owns_slot:
                self.owns_slot = self.service.job_lock.acquire(blocking=False)
            ticket['ready'] = bool(eligible and self.owns_slot and not self.active())
            if ticket['ready']:
                self.state['draining'] = True
            ticket['expires'] = time.time() + 180
            write_json(self.path, self.state)
            return {'ready': ticket['ready']}

    def tick(self):
        with self.lock:
            tickets = self.state['tickets']
            expired = [key for key, ticket in tickets.items() if ticket['expires'] < time.time()]
            for key in expired:
                del tickets[key]
            if expired:
                write_json(self.path, self.state)
            job_id = self.state['resume']
            if any(t['ready'] for t in tickets.values()):
                return
            if self.state.get('draining'):
                if not self.owns_slot:
                    self.owns_slot = self.service.job_lock.acquire(blocking=False)
                if not self.owns_slot or not self.gpu_idle():
                    return
                self.state['draining'] = False
                write_json(self.path, self.state)
            if self.owns_slot:
                self.service.job_lock.release()
                self.owns_slot = False
            if not job_id:
                return
            try:
                job = self.service.store.item('jobs', job_id)
            except KeyError:
                self.state['resume'] = None
                write_json(self.path, self.state)
                return
            control = self.control(job)
            pending_pause = any(t['job'] == job_id and t['mode'] == 'pause' for t in tickets.values())
            if job['status'] == 'paused' and control.get('generation_handoff'):
                if pending_pause:
                    return
                if not self.gpu_idle():
                    return
                try:
                    self.service.resume_training(job_id, generation_endpoint=self.state['endpoint'])
                except Conflict:
                    return
                except ValueError as exc:
                    job.setdefault('messages', []).append(f'Automatic resume needs attention: {exc}')
                    self.service.store.put_item('jobs', job)
            elif (not pending_pause and job['status'] == 'running' and control.get('action') == 'pause'
                  and control.get('generation_handoff') and not control.get('stop_sent')):
                self.service.monitor.action(job_id, 'continue')
            elif control.get('generation_handoff') and (job['status'] in {'queued', 'running'}
                    or (job['status'] == 'cancelled' and control.get('checkpoint_confirmed') is not None)):
                return
            self.state['resume'] = None
            write_json(self.path, self.state)

    def gpu_idle(self):
        endpoint = self.state['endpoint']
        queue = request(endpoint + '/queue', timeout=3)
        jobs = request(endpoint + '/promptstudio/jobs', timeout=3)
        return (not queue['queue_running'] and not queue['queue_pending']
                and not any(j['state'] in {'running', 'queued'} for j in jobs['jobs']))

    def announce_training(self, active):
        try:
            request(self.service.settings()['prompt_studio_url'] + '/promptstudio/lora-studio/training/connect',
                    {'origin': self.service.comparisons.origin, 'active': active}, timeout=3)
            self.announced_active = active
        except RuntimeError:
            pass

    def watch(self):
        while not self.closed.wait(1):
            try:
                if self.announce and time.monotonic() - self.last_announcement >= 15:
                    self.last_announcement = time.monotonic()
                    active = bool(self.active() or self.state['resume'])
                    if self.announced_active or (active and self.service.settings()['integration'] != 'standalone'):
                        self.announce_training(active)
                self.tick()
            except (RuntimeError, OSError, KeyError, ValueError):
                # An unreachable queue cannot establish that the GPU is idle.
                continue

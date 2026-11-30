"""Windows CPU supervisor for a frozen, time-bounded paired confirmation.

Only owns its explicit child processes. No live API access or policy tuning.
Completed four-field rounds form the analysis sample; partial final rounds are
retained but excluded. Progress, memory and deadlines never depend on profits.
"""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('fish5', 'fish4_reg1', 'fish3_reg2', 'fish2_reg3')
GIB = 1024 ** 3


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def complete_prefix(completed, field_count=4):
    n = 0
    while all((n, f) in completed for f in range(field_count)):
        n += 1
    return n


def seed_for(round_id, field_id, size):
    return 1_100_000_000 + field_id * 100_000_000 + round_id * size


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in
        ('total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'extended')]


class ProcessMemory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in
        ('peak_rss', 'rss', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]


class BasicLimits(ctypes.Structure):
    _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                ('flags', wintypes.DWORD), ('min_working', ctypes.c_size_t),
                ('max_working', ctypes.c_size_t), ('active_limit', wintypes.DWORD),
                ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]


class IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [('basic', BasicLimits), ('io', IoCounters)] + [
        (n, ctypes.c_size_t) for n in ('process_memory', 'job_memory', 'peak_process', 'peak_job')]


class WindowsResources:
    def __init__(self):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
        self.kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        self.job = self.kernel.CreateJobObjectW(None, None)
        info = ExtendedLimits()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.job or not self.kernel.SetInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())

    def available(self):
        m = MemoryStatus()
        m.length = ctypes.sizeof(m)
        if not self.kernel.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise ctypes.WinError(ctypes.get_last_error())
        return m.avail_phys

    def rss(self, process):
        m = ProcessMemory()
        m.cb = ctypes.sizeof(m)
        if self.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(process._handle)), ctypes.byref(m), m.cb):
            return m.rss
        return 0

    def assign(self, process, affinity):
        handle = wintypes.HANDLE(int(process._handle))
        if not self.kernel.AssignProcessToJobObject(self.job, handle):
            process.kill()
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.kernel.SetProcessAffinityMask(handle, affinity):
            process.kill()
            raise ctypes.WinError(ctypes.get_last_error())

    def kill_all(self):
        self.kernel.TerminateJobObject(self.job, 124)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'runs/full-confirmation-50m')
    ap.add_argument('--deadline', required=True)
    ap.add_argument('--workers', type=int, default=30)
    ap.add_argument('--shard-size', type=int, default=2048)
    ap.add_argument('--max-rounds', type=int, default=2048)
    ap.add_argument('--job-timeout', type=float, default=600)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'shards').mkdir(exist_ok=True)
    deadline = datetime.fromisoformat(args.deadline.replace('Z', '+00:00')).timestamp()
    if deadline <= time.time() or not 1 <= args.workers <= 32 or args.shard_size < 1:
        ap.error('require future deadline, 1..32 workers, and positive shard size')
    resources = WindowsResources()
    equivalence = json.loads((out / 'cache-equivalence.json').read_text())
    if not equivalence['passed']:
        raise RuntimeError('cache equivalence must pass before compute')
    cache = out / 'playable-v64.json'
    book = ROOT / 'artifacts/opponent-ranges/book-sim.json'
    table = ROOT / 'artifacts/large-open/table-train-001.json'
    measured = out / 'measured-profiles.json'
    paths = [cache, book, table, measured, ROOT / 'scripts/range_profile_benchmark.py']
    protocol = dict(schema='triplo-budget-confirmation-v1', supervisor_pid=os.getpid(),
                    start_utc=datetime.now(timezone.utc).isoformat(), budget_start_utc='2026-11-30T19:27:01Z',
                    deadline_utc=args.deadline, workers=args.workers, shard_size=args.shard_size,
                    max_rounds=args.max_rounds, fields=list(FIELDS), arms=['v8', 'all'],
                    seed_formula='1100000000 + field_index*100000000 + round_index*shard_size',
                    selection='Largest contiguous prefix of rounds with all four field shards complete; no partial rounds in primary analysis.',
                    primary='Fresh-only, equal weights across fish4_reg1/fish3_reg2/fish2_reg3, paired stratified 95% normal interval; one frozen candidate.',
                    secondary='All fields equally weighted, historical live mix .04/.48/.40/.08, large absolute outcomes and capped +/-50 BB.',
                    policy='Frozen full combination vs exact live v8-fast settings at 250 BB; no tuning, no significance-based stopping, no live changes.',
                    retry='Up to two retries for infrastructure failures; persistent failures abort further work. Resource-interrupted shards retry unchanged.',
                    memory_policy='Full peak/startup reservation for the first 10 seconds; then reserve 15% of observed RSS for growth, retaining the 2.5 GiB floor and 1.5 GiB emergency retirement threshold.',
                    preliminary_confirmation='Earlier fixed 65536-deal stage is retained separately; no selection-stage outcomes enter primary result.',
                    hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if (out / 'protocol.json').exists():
        prior = json.loads((out / 'protocol.json').read_text())
        if prior['hashes'] != protocol['hashes'] or prior['shard_size'] != args.shard_size or prior['deadline_utc'] != args.deadline:
            raise RuntimeError('resume would change frozen experiment settings')
        protocol['start_utc'] = prior['start_utc']
        protocol['resumed_utc'] = datetime.now(timezone.utc).isoformat()
    atomic_json(out / 'protocol.json', protocol)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONPATH'] = str(Path(sys.prefix) / 'Lib/site-packages') + os.pathsep + str(ROOT)
    python = sys._base_executable
    affinity = (1 << min(args.workers, 30)) - 1
    queue = [(r, f, 0) for r in range(args.max_rounds) for f in range(4)]
    active, completed, failures, durations = {}, set(), [], []
    for marker in (out / 'shards').glob('*.done.json'):
        m = json.loads(marker.read_text())
        raw = marker.with_name(marker.name.replace('.done.json', '.json'))
        if hashlib.sha256(raw.read_bytes()).hexdigest() != m['sha256'] or m['deals'] != args.shard_size:
            raise RuntimeError(f'invalid prior completed shard: {marker}')
        completed.add((m['round'], FIELDS.index(m['field'])))
    queue = [job for job in queue if job[:2] not in completed]
    heapq.heapify(queue)
    stopped = threading.Event()
    stop_reason = 'deadline'
    peak_rss = 250 * 1024 ** 2
    start = time.time()
    log_file = (out / 'supervisor.log').open('a', encoding='utf-8', buffering=1)

    def log(event, **values):
        log_file.write(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **values)) + '\n')

    def enforce_deadline():
        stopped.set()
        resources.kill_all()

    watchdog = threading.Timer(max(0, deadline - time.time()), enforce_deadline)
    watchdog.daemon = True
    watchdog.start()
    log('started', pid=os.getpid(), max_workers=args.workers, deadline=args.deadline)
    last_status = last_log = 0
    try:
        while time.time() < deadline - 10 and not stopped.is_set():
            for key, record in list(active.items()):
                p = record['process']
                rss = resources.rss(p)
                peak_rss = max(peak_rss, rss)
                code = p.poll()
                timed_out = code is None and time.time() - record['started'] > args.job_timeout
                if timed_out:
                    p.kill()
                    code = p.wait(timeout=3)
                if code is None:
                    continue
                record['log'].close()
                del active[key]
                error = None
                if code == 0:
                    try:
                        result = json.loads(record['output'].read_text())
                        field = FIELDS[key[1]]
                        block = result['fields'][field]
                        assert len(block['rows']) == args.shard_size
                        assert block['illegal'] == 0 and block['replay_identical']
                        assert block['rows'][0]['seed'] == seed_for(*key, args.shard_size)
                        assert block['rows'][-1]['seed'] == seed_for(*key, args.shard_size) + args.shard_size - 1
                        assert result['args']['arms'] == "['v8', 'all']"
                        durations.append(time.time() - record['started'])
                        atomic_json(record['output'].with_suffix('.done.json'), dict(round=key[0], field=field, deals=args.shard_size,
                                    sha256=hashlib.sha256(record['output'].read_bytes()).hexdigest()))
                        completed.add(key)
                        log('completed', round=key[0], field=field, seconds=durations[-1])
                    except Exception as exc:
                        error = repr(exc)
                else:
                    error = f'exit {code}' + (' timeout' if timed_out else '')
                if error:
                    failures.append(dict(round=key[0], field=FIELDS[key[1]], attempt=record['attempt'], error=error))
                    log('failed', **failures[-1])
                    if record['attempt'] < 2:
                        heapq.heappush(queue, (*key, record['attempt'] + 1))
                    else:
                        stop_reason = 'persistent_failure'
                        stopped.set()
            available = resources.available()
            if available < 1.5 * GIB and active:
                # Retire newest owned workers before paging threatens the live bot.
                key = max(active, key=lambda k: active[k]['started'])
                record = active.pop(key)
                record['process'].kill()
                record['process'].wait(timeout=3)
                record['log'].close()
                heapq.heappush(queue, (*key, record['attempt']))
                log('memory_retirement', round=key[0], field=FIELDS[key[1]])
            while queue and len(active) < args.workers and not stopped.is_set() and time.time() < deadline - 40:
                reservation = max(350 * 1024 ** 2, peak_rss * 1.15)
                startup_reservations = 0
                for record in active.values():
                    rss = resources.rss(record['process'])
                    # Mature workers have an observed footprint. Reserving every
                    # process's all-time peak indefinitely strands usable RAM.
                    startup_reservations += (max(0, reservation-rss)
                                             if time.time()-record['started'] < 10 else .15*rss)
                if resources.available() - startup_reservations < 2.5 * GIB + reservation:
                    break
                r, f, attempt = heapq.heappop(queue)
                key = (r, f)
                output = out / 'shards' / f'r{r:05d}-{FIELDS[f]}.json'
                handle = output.with_suffix('.log').open('w', encoding='utf-8')
                command = [python, '-u', str(ROOT/'scripts/range_profile_benchmark.py'), '--cache', str(cache),
                           '--book', str(book), '--large-open-table', str(table), '--measured-profiles', str(measured),
                           '--deals', str(args.shard_size), '--seed', str(seed_for(r, f, args.shard_size)),
                           '--fields', FIELDS[f], '--arms', 'v8', 'all', '--replay', '4', '--out', str(output)]
                p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                resources.assign(p, affinity)
                active[key] = dict(process=p, log=handle, output=output, attempt=attempt, started=time.time())
                log('launched', round=r, field=FIELDS[f], pid=p.pid, attempt=attempt)
            now = time.time()
            if now - last_status >= 5:
                rounds = complete_prefix(completed)
                atomic_json(out/'status.json', dict(supervisor_pid=os.getpid(), state='running', updated_utc=datetime.now(timezone.utc).isoformat(),
                            deadline_utc=args.deadline, elapsed_seconds=now-start, active_workers=len(active), max_workers=args.workers,
                            free_ram_gib=resources.available()/GIB, peak_worker_rss_gib=peak_rss/GIB,
                            completed_jobs=len(completed), completed_deals=len(completed)*args.shard_size,
                            balanced_complete_rounds=rounds, balanced_paired_deals=rounds*4*args.shard_size,
                            field_completed_jobs={FIELDS[f]:sum(k[1]==f for k in completed) for f in range(4)},
                            mean_job_seconds=sum(durations)/len(durations) if durations else None,
                            failures=failures, active=[dict(round=k[0],field=FIELDS[k[1]],pid=v['process'].pid) for k,v in active.items()]))
                last_status = now
            if now - last_log >= 60:
                log('heartbeat', active=len(active), completed=len(completed), free_ram_gib=resources.available()/GIB)
                last_log = now
            if not queue and not active:
                stop_reason = 'queue_complete'
                break
            time.sleep(1)
    except BaseException as exc:
        stop_reason = 'supervisor_error'
        log('supervisor_error', error=repr(exc))
        raise
    finally:
        resources.kill_all()
        for record in active.values():
            try:
                record['process'].wait(timeout=3)
            except subprocess.TimeoutExpired:
                record['process'].kill()
            record['log'].close()
        watchdog.cancel()
        rounds = complete_prefix(completed)
        atomic_json(out/'status.json', dict(supervisor_pid=os.getpid(),state='stopped',reason=stop_reason,
                    updated_utc=datetime.now(timezone.utc).isoformat(),deadline_utc=args.deadline,
                    completed_jobs=len(completed),completed_deals=len(completed)*args.shard_size,
                    balanced_complete_rounds=rounds,balanced_paired_deals=rounds*4*args.shard_size,
                    active_workers=0,failures=failures))
        log('stopped',reason=stop_reason,completed=len(completed),balanced_rounds=rounds)
        log_file.close()


if __name__ == '__main__':
    main()

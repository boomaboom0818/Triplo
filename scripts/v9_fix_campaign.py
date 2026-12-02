"""Run ``scripts/v9_fix_benchmark.py`` in shards (niced, bounded workers) and summarize.

Shard seeds: ``seed + field_index * 10_000_000 + shard * shard_size`` (field
order fish5, fish4_reg1, fish3_reg2, fish2_reg3), so a run is fully
determined by ``--seed``, ``--deals`` and ``--shard-size``. Completed shards
are reused on restart. The summary pools all shards per field and reports
per-field paired differences, the historical live-mix weighting
(.04/.48/.40/.08), the live v9 mix (0/.178/.447/.375) and an equal-weight mix.

    python -m scripts.v9_fix_campaign --name tune --seed 4100000000 --deals 32768 \\
        --arms v9 pg0.2 pg0.25 3b --workers 3
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.v9_fix_benchmark import LIVE_WEIGHTS, V9_LIVE_WEIGHTS, est, weighted

FIELDS = ('fish5', 'fish4_reg1', 'fish3_reg2', 'fish2_reg3')


def summarize(out_dir, arms):
    rows = {f: [] for f in FIELDS}
    meta = dict(verify=True, verified=0, illegal=0, shards=0, sources=None)
    for path in sorted(out_dir.glob('shard-*.json')):
        rep = json.loads(path.read_text())
        meta['shards'] += 1
        if meta['sources'] is None:
            meta['sources'] = rep['sources']
        else:
            diff = {k for k in meta['sources'] if meta['sources'][k] != rep['sources'].get(k)}
            if any(k.startswith('poker/') for k in diff):
                raise RuntimeError(f'{path} was produced by different policy sources: {sorted(diff)}')
            meta.setdefault('harness_source_differences', set()).update(diff)
        for f, block in rep['fields'].items():
            rows[f].extend(block['rows'])
            meta['verify'] &= block['verify_identical']
            meta['verified'] += block['verified_deals']
            meta['illegal'] += block['illegal']
    meta['harness_source_differences'] = sorted(meta.get('harness_source_differences', ()))
    summary = dict(meta=meta, fields={}, live_weighted={}, v9_live_weighted={}, equal_weighted={})
    for f in FIELDS:
        rs = sorted(rows[f], key=lambda r: r['seed'])
        if not rs:
            continue
        assert len({r['seed'] for r in rs}) == len(rs), 'duplicate seeds'
        block = dict(n=len(rs), v9=est([r['v9'] for r in rs]), arms={},
                     guard_veto_deals=sum(bool(r['guard_vetoes']) for r in rs),
                     light_3bet_deals=sum(r['light'] for r in rs))
        for a in arms[1:]:
            d = [r[a] - r['v9'] for r in rs]
            cap = [max(-50, min(50, r[a])) - max(-50, min(50, r['v9'])) for r in rs]
            block['arms'][a] = dict(delta=est(d), delta_capped50=est(cap),
                                    changed=sum(r['changed'][a] for r in rs))
        summary['fields'][f] = block
    for a in arms[1:]:
        per = {f: summary['fields'][f]['arms'][a]['delta'] for f in summary['fields']}
        summary['live_weighted'][a] = weighted(per, LIVE_WEIGHTS)
        summary['v9_live_weighted'][a] = weighted(per, {f: w for f, w in V9_LIVE_WEIGHTS.items() if w})
        summary['equal_weighted'][a] = weighted(per, {f: .25 for f in FIELDS})
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--deals', type=int, required=True, help='paired deals per field')
    ap.add_argument('--shard-size', type=int, default=4096)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--regs', choices=('v9', 'styled'), default='v9')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--verify', type=int, default=8)
    ap.add_argument('--cache', default='runs/sim/playable-v64.json')
    ap.add_argument('--measured-profiles', default='runs/sim/measured-profiles.json')
    args = ap.parse_args()
    if not 1 <= args.workers <= 8:
        ap.error('1-8 workers (niced); leave cores for the live client on this machine')
    out = REPO / 'runs/v9-fix' / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / 'campaign.json').write_text(json.dumps(vars(args), indent=1))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    jobs = []
    for fi, field in enumerate(FIELDS):
        for shard in range(0, args.deals, args.shard_size):
            seed = args.seed + fi * 10_000_000 + shard
            path = out / f'shard-{field}-{shard:07d}.json'
            if path.exists() and json.loads(path.read_text()).get('elapsed_s') is not None:
                continue
            jobs.append((field, seed, min(args.shard_size, args.deals - shard), path))

    def run(job):
        field, seed, n, path = job
        cmd = ['nice', '-n', '19', sys.executable, '-m', 'scripts.v9_fix_benchmark', '--cache', args.cache,
               '--measured-profiles', args.measured_profiles, '--deals', str(n), '--seed', str(seed),
               '--fields', field, '--regs', args.regs, '--verify', str(args.verify),
               '--arms', *args.arms, '--out', str(path)]
        t = time.time()
        with path.with_suffix('.log').open('w') as log:
            code = subprocess.call(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f'{path.name} exit={code} {time.time() - t:.0f}s', flush=True)
        return code

    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(run, jobs))
    if any(codes):
        raise SystemExit(f'{sum(c != 0 for c in codes)} shards failed')
    summary = summarize(out, args.arms)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(meta=summary['meta'] | dict(sources=None), live_weighted=summary['live_weighted'],
                          v9_live_weighted=summary['v9_live_weighted']),
                     indent=1))


if __name__ == '__main__':
    main()

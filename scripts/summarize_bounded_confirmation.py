"""Memory-bounded final summary of complete, outcome-independent confirmation rounds."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bounded_confirmation import FIELDS, complete_prefix


def fresh_stats():
    return dict(n=0, sum=0., sumsq=0., capped_sum=0., capped_sumsq=0., changes=0,
                large_n=0, large_delta=0., other_delta=0., base_sum=0., candidate_sum=0.)


def estimate(stats, weights, capped=False):
    total = sum(weights.values())
    mu = variance = 0.
    for f, w in weights.items():
        p = stats[f]
        n = p['n']
        key = 'capped_' if capped else ''
        s, ss = p[key+'sum'], p[key+'sumsq']
        v = max(0., (ss - s*s/n)/(n-1)) if n > 1 else 0.
        mu += w/total * s/n
        variance += (w/total)**2 * v/n
    se = math.sqrt(variance)*100
    mean = mu*100
    return dict(delta_bb100=mean, se_bb100=se, ci95=[mean-1.96*se,mean+1.96*se])


def summarize(run, output):
    status = json.loads((run/'status.json').read_text())
    if status['state'] != 'stopped':
        raise RuntimeError('Supervisor must stop before final analysis')
    protocol = json.loads((run/'protocol.json').read_text())
    markers = {}
    for p in (run/'shards').glob('*.done.json'):
        m = json.loads(p.read_text())
        markers[(m['round'], FIELDS.index(m['field']))] = (p, m)
    rounds = complete_prefix(set(markers))
    if rounds < 1:
        raise RuntimeError('No complete four-field round available')
    stats = {f: fresh_stats() for f in FIELDS}
    round_means = []
    source_hashes = None
    replays = 0
    dataset = run/'paired-returns.jsonl.gz'
    cache_hash = hashlib.sha256((run/'playable-v64.json').read_bytes()).hexdigest()
    table_hash = hashlib.sha256((ROOT/'artifacts/large-open/table-train-001.json').read_bytes()).hexdigest()
    measured_hash = hashlib.sha256((run/'measured-profiles.json').read_bytes()).hexdigest()
    with dataset.open('wb') as destination:
        with gzip.GzipFile(fileobj=destination, mode='wb', mtime=0) as compact:
            for r in range(rounds):
                current_means = []
                for fi, field in enumerate(FIELDS):
                    marker, m = markers[(r,fi)]
                    path = marker.with_name(marker.name.replace('.done.json','.json'))
                    data = path.read_bytes()
                    assert hashlib.sha256(data).hexdigest() == m['sha256'], path
                    report = json.loads(data)
                    assert report['cache_sha256'] == cache_hash
                    assert report['large_open_table_sha256'] == table_hash
                    assert report['measured_profiles_sha256'] == measured_hash
                    if source_hashes is None:
                        source_hashes = report['sources']
                    assert report['sources'] == source_hashes
                    block = report['fields'][field]
                    assert block['illegal'] == 0 and block['replay_identical']
                    assert len(block['rows']) == protocol['shard_size']
                    replays += block['replay_checked']
                    p = stats[field]
                    shard_sum = 0.
                    for row in block['rows']:
                        base, candidate = row['v8'], row['all']
                        assert math.isfinite(base) and math.isfinite(candidate)
                        delta = candidate-base
                        cap = max(-50,min(50,candidate))-max(-50,min(50,base))
                        p['n']+=1; p['sum']+=delta; p['sumsq']+=delta*delta
                        p['capped_sum']+=cap; p['capped_sumsq']+=cap*cap
                        p['base_sum']+=base; p['candidate_sum']+=candidate
                        p['changes']+=row['changed']['all']
                        shard_sum += delta
                        if max(abs(base),abs(candidate)) >= 50:
                            p['large_n']+=1; p['large_delta']+=delta
                        else:
                            p['other_delta']+=delta
                        values=[r,fi,row['seed'],base,candidate,row['changed']['all']]
                        compact.write((json.dumps(values,separators=(',',':'))+'\n').encode())
                    if fi:
                        current_means.append(shard_sum/len(block['rows']))
                round_means.append(statistics.mean(current_means))
    primary = estimate(stats,{f:1 for f in FIELDS[1:]})
    if rounds>1:
        cluster_se=statistics.stdev(round_means)/math.sqrt(rounds)*100
        primary['round_cluster_ci95']=[primary['delta_bb100']-1.96*cluster_se,primary['delta_bb100']+1.96*cluster_se]
    summary=dict(schema='triplo-large-confirmation-v1',created_utc=datetime.now(timezone.utc).isoformat(),
                 status=status,protocol=protocol,balanced_rounds=rounds,
                 pairs_per_field=stats[FIELDS[0]]['n'],total_paired_deals=sum(p['n'] for p in stats.values()),
                 primary_pairs=sum(stats[f]['n'] for f in FIELDS[1:]),primary=primary,
                 all_four_equal=estimate(stats,{f:1 for f in FIELDS}),
                 historical_live_mix=estimate(stats,dict(zip(FIELDS,(.04,.48,.40,.08)))),
                 capped50_primary=estimate(stats,{f:1 for f in FIELDS[1:]},capped=True),
                 fields={f:dict(stats=p,estimate=estimate(stats,{f:1})) for f,p in stats.items()},
                 excluded_complete_shards_after_prefix=len(markers)-rounds*4,
                 deterministic_replay_outcomes=replays,illegal_actions=0,source_hashes=source_hashes,
                 compact_returns=str(dataset),compact_returns_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                 compact_columns=['round','field_index','seed','v8_bb','candidate_bb','action_changed'],
                 cache_equivalence=json.loads((run/'cache-equivalence.json').read_text()),
                 notes=['Fresh-only primary comparison: same three mixed fields as original full-combination trial.',
                        'Four-field rounds selected only by completion and frozen deadline, never by profits.',
                        'Normal intervals use stratified paired per-deal standard errors; round-cluster interval is a sensitivity check.',
                        'Large-outcome threshold is absolute payoff, not total pot size.',
                        'Fixed rich style profiles and 250 BB stacks remain simulation assumptions.',
                        'No live changes, no refitting, no early stopping for significance.'])
    old_path=ROOT/'runs/integration/all-three-4096.json'
    if old_path.exists():
        old=json.loads(old_path.read_text())
        old_stats={}
        for f in FIELDS[1:]:
            d=[x['all']-x['v8'] for x in old['fields'][f]['rows']]
            old_stats[f]=dict(n=len(d),sum=sum(d),sumsq=sum(x*x for x in d))
        prior=estimate(old_stats,{f:1 for f in FIELDS[1:]})
        summary['prior_selection_stage_not_pooled']=dict(pairs=12288,estimate=prior)
        summary['primary_interval_width_reduction_fraction']=1-primary['se_bb100']/prior['se_bb100']
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    shutil.copyfile(run/'protocol.json',output/'protocol.json')
    shutil.copyfile(run/'cache-equivalence.json',output/'cache-equivalence.json')
    print(json.dumps(dict(primary=summary['primary'],pairs=summary['total_paired_deals'],
                         live_mix=summary['historical_live_mix'],output=str(output)),indent=2))
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=ROOT/'runs/full-confirmation-50m')
    ap.add_argument('--out',type=Path,default=ROOT/'artifacts/full-confirmation-50m')
    a=ap.parse_args()
    summarize(a.run.resolve(),a.out.resolve())


if __name__=='__main__':main()

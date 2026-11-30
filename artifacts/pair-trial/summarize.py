"""Reproduce the frozen pair-trial summary from raw paired outcomes."""
import hashlib
import gzip
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts' / 'pair-trial'
INPUTS = ['runs/integration/pairs-fish5-fish4-8192.json',
          'runs/integration/pairs-fish3-fish2-8192.json']
ARMS = {'rp_guards': 'Guards + ranges', 'lo_rp': 'Ranges + larger opens',
        'lo_guards': 'Larger opens + guards'}
WEIGHTS = dict(fish5=.04, fish4_reg1=.48, fish3_reg2=.40, fish2_reg3=.08)
Z = statistics.NormalDist().inv_cdf(1 - .05 / (2 * len(ARMS)))


def estimate(fields, weights):
    mass = sum(weights.values())
    w = {f: v / mass for f, v in weights.items()}
    mean = sum(w[f] * statistics.mean(fields[f]) for f in w) * 100
    se = math.sqrt(sum(w[f] ** 2 * statistics.variance(fields[f]) / len(fields[f]) for f in w)) * 100
    return dict(delta_bb100=mean, se_bb100=se,
                ci95=[mean - 1.96 * se, mean + 1.96 * se],
                simultaneous_ci95=[mean - Z * se, mean + Z * se])


def main():
    reports = [json.loads((ROOT / p).read_text()) for p in INPUTS]
    first = reports[0]
    fields = {}
    for report in reports:
        assert report['cache_sha256'] == first['cache_sha256']
        assert report['large_open_table_sha256'] == first['large_open_table_sha256']
        assert report['sources'] == first['sources']
        assert report['books'] == first['books']
        for f, block in report['fields'].items():
            assert f not in fields, 'overlapping fields'
            assert len(block['rows']) == 8192 and block['illegal'] == 0 and block['replay_identical']
            assert len({r['seed'] for r in block['rows']}) == 8192
            fields[f] = block
    assert set(fields) == set(WEIGHTS)
    results = {}
    for arm, label in ARMS.items():
        diffs, capped, by_field = {}, {}, {}
        big_sum = small_sum = 0.0
        big_n = changes = 0
        for f, block in fields.items():
            rows = block['rows']
            diffs[f] = [r[arm] - r['v8'] for r in rows]
            capped[f] = [max(-50, min(50, r[arm])) - max(-50, min(50, r['v8'])) for r in rows]
            by_field[f] = estimate({f: diffs[f]}, {f: 1})
            changes += sum(r['changed'][arm] for r in rows)
            for row, delta in zip(rows, diffs[f]):
                if max(abs(row[arm]), abs(row['v8'])) >= 50:
                    big_n += 1
                    big_sum += delta
                else:
                    small_sum += delta
        equal = {f: 1 for f in fields}
        results[arm] = dict(label=label, equal_weight=estimate(diffs, equal),
                            historical_live_mix=estimate(diffs, WEIGHTS),
                            capped50_equal_weight=estimate(capped, equal),
                            by_field=by_field, changed_hands=changes,
                            net_delta_bb=sum(sum(v) for v in diffs.values()),
                            large_outcomes=dict(threshold_abs_payoff_bb=50, hands=big_n, net_delta_bb=big_sum),
                            other_outcomes_net_delta_bb=small_sum)
    summary = dict(schema='triplo-pair-trial-v1', deals_per_pair=32768, comparisons=results,
                   checkpoint_sha256='d553036c8e2b5a4d7e590d15195486c6b2387fdfedb6ead19a8469261a9d7674',
                   cache_sha256=first['cache_sha256'], table_sha256=first['large_open_table_sha256'],
                   source_hashes=first['sources'], simultaneous_interval_z=Z,
                   field_seeds={f: [b['rows'][0]['seed'], b['rows'][-1]['seed']] for f, b in fields.items()},
                   raw_files={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in INPUTS},
                   component_usage=[r['component_usage'] for r in reports],
                   replay_checks=sum(b['replay_checked'] for b in fields.values()),
                   illegal_actions=0, production_changed=False,
                   notes=['Primary estimates use equal field weights and stratified paired standard errors.',
                          'Bonferroni intervals control three candidate-v8 comparisons using the normal approximation.',
                          'Historical live weights are .04/.48/.40/.08; they are not a new estimate of current traffic.',
                          'Large-outcome breakdown uses absolute payoff, not actual total pot size.',
                          'Profiles and learned preflop table are frozen. No tuning on evaluation deals.',
                          'Simulated style-level profiles are richer than most real-name profiles.'])
    OUT.mkdir(parents=True, exist_ok=True)
    # Retain the synthetic numeric outcomes in a compact committed artifact so
    # estimates remain independently auditable without the full local reports.
    raw = OUT / 'paired-returns.jsonl.gz'
    with raw.open('wb') as destination:
        with gzip.GzipFile(fileobj=destination, mode='wb', mtime=0) as compressed:
            for f, block in fields.items():
                for row in block['rows']:
                    record = dict(field=f, seed=row['seed'], v8=row['v8'],
                                  **{a: row[a] for a in ARMS}, changed=row['changed'])
                    compressed.write((json.dumps(record, separators=(',', ':')) + '\n').encode())
    summary['compact_returns_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    summary['compact_returns'] = 'artifacts/pair-trial/paired-returns.jsonl.gz'
    summary['notes'].append('Per-field intervals are exploratory, not jointly corrected over all fields.')
    summary['notes'].append('Component usage counters include replay hands.')
    summary['notes'].append('Hero and regular stacks are 250 BB; live accumulated stacks can differ.')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    for key, r in results.items():
        print(key, json.dumps(dict(primary=r['equal_weight'], live_mix=r['historical_live_mix'],
                                   changed=r['changed_hands'], large=r['large_outcomes'])))


if __name__ == '__main__':
    main()

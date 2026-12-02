"""Combine ``scripts/no_limp_benchmark.py`` shard reports into per-field and weighted deltas.

    python -m scripts.summarize_no_limp runs/nolimp/tune/shard-*.json [--out summary.json]

Deltas are paired (arm minus v9 on the same deal) in BB/100 with normal 95% intervals.
Weighted rows combine field means with fixed weights; their standard error combines the
independent field standard errors.
"""
import argparse
import json
from math import sqrt
from pathlib import Path

FIELDS = ('fish5', 'fish4_reg1', 'fish3_reg2', 'fish2_reg3')
WEIGHTS = {
    'v9_live_mix': {'fish5': 0., 'fish4_reg1': .20, 'fish3_reg2': .42, 'fish2_reg3': .38},
    'historical_mix': {'fish5': .04, 'fish4_reg1': .48, 'fish3_reg2': .40, 'fish2_reg3': .08},
    'equal': {f: .25 for f in FIELDS},
}


def moments(vals):
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, sqrt(var / n), n


def fmt(m, se):
    return dict(bb100=round(100 * m, 2), ci95=[round(100 * (m - 1.96 * se), 2), round(100 * (m + 1.96 * se), 2)])


def summarize(paths):
    reports = [json.loads(Path(p).read_text()) for p in paths]
    arms = list(reports[0]['arms'])
    seeds = set()
    rows = {f: [] for f in FIELDS}
    for r in reports:
        assert list(r['arms']) == arms, 'shards ran different arms'
        for f, block in r['fields'].items():
            for row in block['rows']:
                assert row[0] not in seeds, f'duplicate seed {row[0]}'
                seeds.add(row[0])
            rows[f].extend(block['rows'])
    out = dict(arms=arms, fields={}, weighted={})
    for f in FIELDS:
        if not rows[f]:
            continue
        base_m, base_se, n = moments([r[1] for r in rows[f]])
        block = dict(deals=n, limp_deals=sum(r[2] for r in rows[f]), v9=fmt(base_m, base_se), arms={})
        for j, a in enumerate(arms):
            m, se, _ = moments([r[3][j] - r[1] for r in rows[f]])
            cm, cse, _ = moments([max(-50, min(50, r[3][j])) - max(-50, min(50, r[1])) for r in rows[f]])
            block['arms'][a] = dict(delta=fmt(m, se), capped50=fmt(cm, cse), _m=m, _se=se)
        out['fields'][f] = block
    for name, w in WEIGHTS.items():
        if not all(f in out['fields'] for f, x in w.items() if x):
            continue
        out['weighted'][name] = {}
        for a in arms:
            m = sum(x * out['fields'][f]['arms'][a]['_m'] for f, x in w.items() if x)
            se = sqrt(sum((x * out['fields'][f]['arms'][a]['_se']) ** 2 for f, x in w.items() if x))
            out['weighted'][name][a] = fmt(m, se)
    for block in out['fields'].values():
        for a in block['arms'].values():
            a.pop('_m'), a.pop('_se')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shards', nargs='+')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    out = summarize(args.shards)
    for f, block in out['fields'].items():
        print(f"{f:11} deals {block['deals']:7d}  limp deals {block['limp_deals']:6d}  v9 {block['v9']['bb100']:+7.1f}")
        for a, s in block['arms'].items():
            d, c = s['delta'], s['capped50']
            print(f"   {a:18} {d['bb100']:+7.2f} [{d['ci95'][0]:+7.2f}, {d['ci95'][1]:+7.2f}]"
                  f"   capped {c['bb100']:+6.2f} [{c['ci95'][0]:+6.2f}, {c['ci95'][1]:+6.2f}]")
    for name, arms in out['weighted'].items():
        print(name)
        for a, d in arms.items():
            print(f"   {a:18} {d['bb100']:+7.2f} [{d['ci95'][0]:+7.2f}, {d['ci95'][1]:+7.2f}]")
    if args.out:
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()

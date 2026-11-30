"""Paired benchmark: Triplo v8-fast vs v8-fast + large-open defense (poker/large_open.py).

Every arm plays the same deals, seats, stacks and opponent RNG (fish_field_benchmark
``deal`` + reseeded seats), so per-deal differences are paired. Baseline ``v8`` is
exactly fish_field_benchmark's ``v8_fast`` arm. Regular seats are v7-fast copies or,
with probability ``--reg-mix``, held-out TEST_FAMILIES large openers (never the
training families); fish are ``StickyFish(seed=7)`` (or plain ``NoCodeFish`` with
``--fish nocode``), whereas training used seed 101. Seeds default to a fresh range
disjoint from training (3.0e9+) and from the earlier v8/v9 benchmarks.

Arms: ``v8``; ``off`` (adapter wrapping v8 with enabled=False: must change 0 hands);
``lo`` (gated table, --z/--min-n); ``best`` (best-mean action, no gate); ``ctx``
(gated, only the --contexts listed).

Writes ``deals-<field>.jsonl`` (one line per deal: seed, hero seat, tags, stacks, the
large-open spot hero faced if any, and per arm net BB, action digest, override flag,
pot) and ``summary.json`` (per-field and live-mix weighted BB/100 with 95% intervals,
identity check, changed hands, per-spot breakdown, table/cache/source hashes).

    python scripts/large_open_benchmark.py --table runs/large-open/train-001/table.json \\
        --deals 1024 --arms v8 off lo best --out runs/large-open/screen-001
"""
import argparse
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.large_open import LargeOpenDefense, LargeOpenTable
from poker.large_open_opponents import TEST_FAMILIES, StickyFish
from poker.nocode_model import NoCodeFish
from scripts import large_open_sim as S
from scripts.fish_field_benchmark import FIELDS

SOURCES = ('poker/large_open.py', 'poker/large_open_opponents.py', 'scripts/large_open_sim.py',
           'scripts/large_open_benchmark.py', 'scripts/fish_field_benchmark.py', 'scripts/v6_field_benchmark.py')


def est(vals):
    n = len(vals)
    if n < 2:
        return dict(bb100=None, ci95=None, n=n, se=None)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    se = sqrt(var / n)
    return dict(bb100=round(100 * m, 2), ci95=[round(100 * (m - 1.96 * se), 2), round(100 * (m + 1.96 * se), 2)],
                n=n, se=round(100 * se, 3))


def weighted(per_field):
    """Live-mix weighted mean of independent per-field estimates (BB/100)."""
    fields = [f for f in per_field if f in S.LIVE_WEIGHTS and per_field[f]['bb100'] is not None]
    if not fields:
        return None
    total = sum(S.LIVE_WEIGHTS[f] for f in fields)
    m = sum(S.LIVE_WEIGHTS[f] / total * per_field[f]['bb100'] for f in fields)
    se = sqrt(sum((S.LIVE_WEIGHTS[f] / total * per_field[f]['se']) ** 2 for f in fields))
    return dict(bb100=round(m, 2), ci95=[round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)], fields=fields)


def build_arms(saved, names, table, args):
    arms = {}
    for n in names:
        base = S.build_v8(saved)
        if n == 'v8':
            arms[n] = base
        elif n == 'off':
            arms[n] = LargeOpenDefense(base, table, enabled=False)
        elif n == 'lo':
            arms[n] = LargeOpenDefense(base, table, mode='gated', z=args.z, min_n=args.min_n)
        elif n.startswith('lo_z'):                       # gated with another z, e.g. lo_z2
            arms[n] = LargeOpenDefense(base, table, mode='gated', z=float(n[4:]), min_n=args.min_n)
        elif n == 'best':
            arms[n] = LargeOpenDefense(base, table, mode='best', min_n=args.min_n)
        elif n == 'ctx':
            arms[n] = LargeOpenDefense(base, table, mode='gated', z=args.z, min_n=args.min_n,
                                       contexts=args.contexts)
        else:
            raise ValueError(n)
    return arms


def run_field(field, first, args, saved, profiles, table, out):
    arms = build_arms(saved, args.arms, table, args)
    fish = StickyFish(seed=7) if args.fish == 'sticky' else NoCodeFish(seed=7)
    pool = S.Seats(saved, fish)
    path = out / f'deals-{field}.jsonl'
    rows = []
    with open(path, 'w') as f:
        for seed in range(first, first + args.deals):
            hero, tags, stacks = S.lineup(field, seed, args.reg_mix, TEST_FAMILIES)
            res = {n: S.play(pol, pool, seed, hero, tags, stacks, profiles) for n, pol in arms.items()}
            spot = res[args.arms[0]]['spot']
            row = dict(seed=seed, hero=hero, tags=tags, stacks=stacks, spot=spot,
                       arms={n: dict(net=r['net'], digest=r['digest'], override=r['override'], pot=r['pot'])
                             for n, r in res.items()})
            f.write(json.dumps(row, separators=(',', ':')) + '\n')
            rows.append(row)
    return rows


def summarize(rows, names):
    base = names[0]
    out = {}
    for n in names:
        nets = [r['arms'][n]['net'] for r in rows]
        d = dict(abs=est(nets))
        if n != base:
            diffs = [r['arms'][n]['net'] - r['arms'][base]['net'] for r in rows]
            d['delta'] = est(diffs)
            d['delta_cap50'] = est([max(-50, min(50, x)) for x in diffs])
            d['changed_hands'] = sum(r['arms'][n]['digest'] != r['arms'][base]['digest'] for r in rows)
            d['overrides'] = sum(r['arms'][n]['override'] for r in rows)
            by = defaultdict(list)
            for r, x in zip(rows, diffs):
                if r['spot']:
                    parts = r['spot'].split('|')
                    opener = parts[3] if len(parts) > 3 else '?'
                    by['|'.join(parts[:3]) + '|' + ('fish' if opener == 'fish' else opener)].append(x)
            d['by_spot'] = {k: dict(sum_bb=round(sum(v), 1), hands=len(v), mean_bb=round(sum(v) / len(v), 3))
                            for k, v in sorted(by.items())}
        out[n] = d
    out['spot_hands'] = sum(1 for r in rows if r['spot'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=None)
    ap.add_argument('--deals', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=3_200_000_000)
    ap.add_argument('--fields', nargs='+', default=list(FIELDS))
    ap.add_argument('--arms', nargs='+', default=['v8', 'off', 'lo'])
    ap.add_argument('--reg-mix', type=float, default=.5)
    ap.add_argument('--fish', choices=('sticky', 'nocode'), default='sticky')
    ap.add_argument('--z', type=float, default=1.0)
    ap.add_argument('--min-n', type=int, default=30)
    ap.add_argument('--contexts', nargs='*', default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.arms[0] != 'v8':
        raise SystemExit('first arm must be v8 (the paired baseline)')
    t0 = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    saved, cache_meta = S.load_saved(args.cache)
    profiles = S.measured_profiles(saved)
    table = LargeOpenTable.load(args.table)
    import hashlib
    report = dict(args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                  cache=cache_meta, profiles=profiles, test_families=TEST_FAMILIES,
                  table_sha256=hashlib.sha256(args.table.read_bytes()).hexdigest(),
                  table_stats=table.doc.get('stats'), sources=S.file_sha(*[REPO / p for p in SOURCES]),
                  fields={})
    for f_idx, field in enumerate(args.fields):
        first = args.seed + f_idx * 1_000_000
        rows = run_field(field, first, args, saved, profiles, table, args.out)
        s = summarize(rows, args.arms)
        s['seeds'] = [first, first + args.deals - 1]
        report['fields'][field] = s
        line = '  '.join(f"{n} {s[n]['delta']['bb100']:+.1f} {s[n]['delta']['ci95']} chg {s[n]['changed_hands']}"
                         for n in args.arms[1:])
        print(f'{field:11} v8 {s["v8"]["abs"]["bb100"]:+.1f}  spots {s["spot_hands"]}  {line}  '
              f'{perf_counter() - t0:.0f}s', flush=True)
    report['weighted'] = {n: weighted({f: report['fields'][f][n]['delta'] for f in report['fields']})
                          for n in args.arms[1:]}
    report['weighted_cap50'] = {n: weighted({f: report['fields'][f][n]['delta_cap50'] for f in report['fields']})
                                for n in args.arms[1:]}
    report['identity_off'] = ({f: report['fields'][f]['off']['changed_hands'] for f in report['fields']}
                              if 'off' in args.arms else None)
    report['elapsed_s'] = round(perf_counter() - t0, 1)
    S.dump_json(args.out / 'summary.json', report)
    print(json.dumps(dict(weighted=report['weighted'], cap50=report['weighted_cap50'],
                          identity_off=report['identity_off']), indent=1))


if __name__ == '__main__':
    main()

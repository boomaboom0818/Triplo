"""Summarize a trained large-open table: coverage, v8's actions, and what the gate changes.

Per context (size|seat|opener|mw): training samples, v8-fast's own action mix in those
samples, and for the gated policy (``--z``, ``--min-n``) how many hand buckets change
action, to what, and the in-sample estimated gain (BB per spot, sample-weighted; this is
training-set evidence, not a held-out result).

    python scripts/large_open_report.py runs/large-open/train-001/table.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poker.large_open import ACTIONS, LargeOpenTable


def summarize(doc, z=1.0, min_n=30):
    out = {}
    for ctx, cells in sorted(doc['cells'].items()):
        n = sum(c['n'] for c in cells.values())
        base = Counter()
        changes = Counter()
        gain = 0.
        for b, c in cells.items():
            base.update(c['base'])
            ch = LargeOpenTable.choose(c, 'gated', z, min_n)
            if ch is not None:
                i = ACTIONS.index(ch)
                changes[f'{b}->{ch}'] = c['n']
                gain += c['dsum'][i]
        out[ctx] = dict(samples=n, buckets=len(cells), v8_actions=dict(base),
                        changed_buckets=len(changes), changed_samples=sum(changes.values()),
                        in_sample_gain_bb_per_spot=round(gain / n, 3) if n else 0.,
                        changes=dict(changes))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('table', type=Path)
    ap.add_argument('--z', type=float, default=1.0)
    ap.add_argument('--min-n', type=int, default=30)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    doc = json.loads(args.table.read_text())
    s = summarize(doc, args.z, args.min_n)
    for ctx, r in s.items():
        print(f"{ctx:18} n={r['samples']:6} v8={r['v8_actions']} changed={r['changed_buckets']}/{r['buckets']} "
              f"({r['changed_samples']} samples) gain/spot={r['in_sample_gain_bb_per_spot']:+.3f}")
    if args.out:
        args.out.write_text(json.dumps(dict(stats=doc.get('stats'), z=args.z, min_n=args.min_n, contexts=s), indent=1))


if __name__ == '__main__':
    main()

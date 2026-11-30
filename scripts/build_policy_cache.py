"""Build a portable, read-only playable policy cache from a history checkpoint.

The benchmarks read ``{'policy': <checkpoint without regrets>}`` from a cache file
(``scripts/v6_field_benchmark.CHECKPOINT_CACHE`` defaults to a Linux /tmp path).
This writes such a cache anywhere, never touching the source checkpoint.

``--preflop-only`` keeps only street-0 rows (compact keys start with the street
digit). v5-fast and later builds run ``learned_postflop=False``, so
``HistoryPolicy.act`` never reads a postflop row and the pruned cache is
decision-identical for them while using a fraction of the memory. Do not use
a pruned cache for builds with learned postflop play.

The checkpoint is scanned as text (values are flat lists and integers), so the
842 MB live checkpoint never has to be materialized as Python objects.

    python scripts/build_policy_cache.py CHECKPOINT --preflop-only --out cache.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROW = re.compile(r'"([^"]*)": (\[[^\]]*\])')
VISIT = re.compile(r'"([^"]*)": (\d+)')


def build(text, preflop_only):
    i = text.index('"sums": {')
    j = text.index('"visits": {', i)
    close = text.index('}', j)
    head = json.loads(text[:i].rstrip().rstrip(',') + '}')
    tail = json.loads('{' + text[close + 1:].lstrip().lstrip(','))
    keep = (lambda k: k[:1] == '0') if preflop_only else (lambda k: True)
    sums = {k: json.loads(v) for k, v in ROW.findall(text, i, j) if keep(k)}
    visits = {k: int(v) for k, v in VISIT.findall(text, j, close + 1) if keep(k)}
    policy = dict(head, **tail)
    policy['regrets'] = {}
    policy['sums'] = sums
    policy['visits'] = visits
    return policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--preflop-only', action='store_true')
    args = ap.parse_args()
    raw = args.checkpoint.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    policy = build(raw.decode('utf-8'), args.preflop_only)
    del raw
    meta = dict(source=str(args.checkpoint), source_sha256=digest,
                prune='preflop-only' if args.preflop_only else 'none',
                rows=len(policy['sums']), visits=len(policy['visits']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(policy=policy, cache=meta), separators=(',', ':')))
    meta['cache_sha256'] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()

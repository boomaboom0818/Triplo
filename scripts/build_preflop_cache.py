"""Stream a history checkpoint into a small preflop-only inference cache, portably.

Every Triplo v5-fast-family build (v7-fast, v8-fast and the simulated v7-fast
regulars) runs ``HistoryPolicy(..., learned_postflop=False)``: it only looks up rows
whose compact key has street 0 (the key's first character), and the pressure guard
only runs on a looked-up row. So a cache holding every street-0 ``sums``/``visits``
entry plus the scalar metadata plays decision-identically to the full checkpoint
for those builds, at a few percent of the memory. (``learned_postflop=True`` builds
need the full checkpoint; ``load_cache`` refuses to pretend otherwise.)

The 842 MB checkpoint is never ``json.load``-ed: it is scanned in chunks, so peak
memory stays near the size of the preflop tables. The output records the source
sha256 so benchmarks can report exactly what they played.

    python scripts/build_preflop_cache.py SOURCE.json --out runs/cache/preflop-cache.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

CACHE_SCHEMA = 'triplo-preflop-cache-v1'
CHUNK = 1 << 24
_SECTION = re.compile(r'"(sums|visits)":\s*\{')
_ENTRY = re.compile(r'\s*"((?:[^"\\]|\\.)*)":\s*(\[[^\]]*\]|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(,|\})')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def _scalar_head(text):
    """Top-level scalar fields that precede the first big table."""
    out = {}
    for m in re.finditer(r'"(\w+)":\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null|\{\})\s*[,}]', text):
        out.setdefault(m.group(1), json.loads(m.group(2)))
    return out


def stream_preflop(path, keep=lambda key: key[:1] == '0'):
    """(metadata, sums, visits) with only the rows ``keep`` accepts."""
    tables = {'sums': {}, 'visits': {}}
    meta = {}
    section = None
    buf = ''
    head = ''
    tail_text = ''
    with open(path, encoding='utf-8') as f:
        while True:
            chunk = f.read(CHUNK)
            buf += chunk
            pos = 0
            while True:
                if section is None:
                    m = _SECTION.search(buf, pos)
                    if not m:
                        if len(head) < 1 << 16:
                            head += buf[pos:]
                        tail_text = (tail_text + buf[pos:])[-(1 << 16):]
                        # keep a short tail in case a section marker spans chunks
                        buf = buf[-32:] if chunk else ''
                        pos = 0
                        break
                    if not meta and len(head) < 1 << 16:
                        head += buf[pos:m.start()]
                    section = m.group(1)
                    pos = m.end()
                    continue
                m = _ENTRY.match(buf, pos)
                if not m:
                    rest = buf[pos:].lstrip()
                    if rest.startswith('}'):  # empty table
                        section = None
                        pos = buf.index('}', pos) + 1
                        continue
                    buf = buf[pos:]
                    pos = 0
                    break
                key = json.loads('"' + m.group(1) + '"')
                if keep(key):
                    tables[section][key] = json.loads(m.group(2))
                pos = m.end()
                if m.group(3) == '}':
                    section = None
            if not chunk:
                break
    meta = _scalar_head(head)
    trailer = _scalar_head(tail_text)
    for k, v in trailer.items():
        meta.setdefault(k, v)
    return meta, tables['sums'], tables['visits']


def build(source, out):
    meta, sums, visits = stream_preflop(source)
    if 'abstraction' not in meta or 'stack_bb' not in meta:
        raise SystemExit(f'missing checkpoint metadata: {sorted(meta)}')
    policy = {k: v for k, v in meta.items() if k not in ('regrets', 'sums', 'visits')}
    policy.update(sums=sums, visits=visits)
    doc = dict(schema=CACHE_SCHEMA, source=str(source), source_sha256=sha256(source),
               filter='street-0 rows only (learned_postflop=False builds)',
               rows=len(sums), visit_rows=len(visits), policy=policy)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(',', ':')))
    return doc


def load_cache(path, learned_postflop=False):
    """Policy dict for ``HistoryPolicy``; refuses learned-postflop use of a preflop cache."""
    doc = json.loads(Path(path).read_text())
    if doc.get('schema') == CACHE_SCHEMA and learned_postflop:
        raise ValueError('preflop-only cache cannot serve learned_postflop=True builds')
    return doc['policy'], doc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    doc = build(args.source, args.out)
    print(json.dumps({k: v for k, v in doc.items() if k != 'policy'}
                     | {'meta': {k: v for k, v in doc['policy'].items() if k not in ('sums', 'visits')}}, indent=1))


if __name__ == '__main__':
    sys.exit(main())

"""Reusable offline CLI for forensic postflop loss, fold, and history auditing.

Example:
    python scripts/postflop_audit.py \\
        --session runs/snapshot-openpoker-20261128-094800/session.jsonl \\
        --trace runs/snapshot-openpoker-20261128-094800/trace.jsonl \\
        --out runs/audit-report.json --markdown runs/audit-report.md
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from poker.postflop_audit import audit_hands, format_markdown_report, load_live_session


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', type=Path, required=True, help='Path to session.jsonl')
    ap.add_argument('--trace', type=Path, required=True, help='Path to trace.jsonl')
    ap.add_argument('--hero-name', default='Triplo', help='Hero player name in trace.jsonl')
    ap.add_argument('--top-losses', type=int, default=35, help='Number of ranked big-loss hands to include')
    ap.add_argument('--min-loss-bb', type=float, default=30.0, help='Minimum loss size in BB for big-loss bucket')
    ap.add_argument('--out', type=Path, required=True, help='Output JSON audit report path')
    ap.add_argument('--markdown', type=Path, default=None, help='Optional Markdown summary path')
    args = ap.parse_args(argv)

    hands, integrity = load_live_session(args.session, args.trace, hero_name=args.hero_name)
    report = audit_hands(hands, integrity, top_losses=args.top_losses, min_loss_bb=args.min_loss_bb)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    md = format_markdown_report(report)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding='utf-8')
    print(md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

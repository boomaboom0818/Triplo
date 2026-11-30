"""Fit live-name profiles using frozen settings; no parameter selection or retuning."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poker.opponent_range_logs import read_session
from poker.opponent_ranges import RangeObservations, RangeProfileBook, file_sha256, fit_book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True,
                        help='Existing book whose shrinkage settings are copied exactly')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    settings = RangeProfileBook.load(args.settings)
    hands, parse = read_session(args.session, args.trace)
    if not hands:
        parser.error('no completed public hands in the supplied snapshot')
    observations = RangeObservations()
    for hand in hands:
        observations.ingest(hand)
    sources = {str(p): file_sha256(p) for p in (args.session, args.trace, args.settings)}
    meta = dict(hands=len(hands), sources=sources, fit='public-only; frozen shrinkage; no selection')
    book = fit_book(observations, settings.shrink, meta=meta)
    book.save(args.out)
    report = dict(meta=meta, parse=parse, profiles=len(book.profiles),
                  shrinkage=asdict(book.shrink), output_sha256=file_sha256(args.out))
    args.out.with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

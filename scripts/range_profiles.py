"""Fit and validate opponent range profiles (poker.opponent_ranges) on a live log snapshot.

Hands are ordered by time and split chronologically: profiles are fitted on the
first ``--train`` share, ``alpha_max`` is selected on the next ``--select`` share
and everything is reported on the final (test) share, which is never used for
fitting or selection. Only public evidence is read (see
``poker.opponent_range_logs``). Metrics on held-out hands:

* preflop: log-likelihood of every exposed holding under the v3 prior
  (``preflop_weight``) and under the profile prior for that player's category;
* full range: log-likelihood of exposed river holdings whose board is known,
  under v3 (``calibrated_range``) and under the profile range (preflop + lines);
* lines: multinomial log-loss of each player's per-street outcome
  (bet / raise / call / check / fold) under population rates and shrunk player rates.

Writes the validation report plus two books: ``train`` (fitted on the train share)
and ``all`` (fitted on every hand, for live use), each with source hashes.

    python scripts/range_profiles.py --session S.jsonl --trace T.jsonl --out-dir runs/range-profiles
"""
import argparse
from dataclasses import replace
import json
from math import log
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.equity_policy import calibrated_range, line_labels
from poker.fast_eval import CARD_ID
from poker.opponent_range_logs import read_session
from poker.opponent_ranges import (OUTCOMES, SCHEMA, RangeObservations, Shrinkage, baseline_key, file_sha256,
                                   fit_book, preflop_key, preflop_roles, profile_range, range_inputs,
                                   range_log_likelihood, street_outcomes)

ALPHAS = (0.0, .25, .5, .75, 1.0)
LINE_K = (20.0, 50.0, 100.0)


def observation(hand):
    """Observation-like public history (seat as position) for line and category labels."""
    history = []
    for seat, street, kind, amount in hand.actions:
        if kind == 'raise':
            action = max(1, int(round(2 * (amount or .5))))
        else:
            action = 'fold' if kind == 'fold' else 'call'
        history.append((seat, seat, street, action, 0, 1 if kind == 'call' else 0))
    return SimpleNamespace(history=tuple(history), street=3)


def observe(hands):
    obs = RangeObservations()
    for h in hands:
        obs.ingest(h)
    return obs


def preflop_scores(hands, book, alpha_max):
    base = prof = 0.0
    n = 0
    for h in hands:
        roles = preflop_roles(h.actions)
        for seat, cards in h.shown.items():
            name = h.names.get(seat)
            cat, size = roles.get(seat, ('check', None))
            if cat == 'check' or name is None:
                continue
            raised = cat in ('open', 'threebet')
            b = range_log_likelihood(baseline_key(raised), cards)
            profile = book.profile_for(name)
            key = None
            if profile is not None and alpha_max > 0:
                scaled = replace(profile, alphas=tuple((c, a * alpha_max) for c, a in profile.alphas))
                key = preflop_key(scaled, cat, size, raised)
            base += b
            prof += range_log_likelihood(key, cards) if key else b
            n += 1
    return dict(n=n, v3=round(base / max(1, n), 4), profile=round(prof / max(1, n), 4),
                gain_per_hand=round((prof - base) / max(1, n), 4))


def _loglik(rng, cards):
    pairs, cumulative, total = rng
    a, b = sorted(CARD_ID[c] for c in cards)
    i = pairs.index((a, b))
    w = cumulative[i] - (cumulative[i - 1] if i else 0.0)
    return log(max(w, 1e-300) / total)


def full_range_scores(hands, book, alpha_max):
    base = prof = 0.0
    n = 0
    for h in hands:
        if not h.board:
            continue
        o = observation(h)
        board = tuple(CARD_ID[c] for c in h.board)
        known = tuple(sorted(board))
        for seat, cards in h.shown.items():
            name = h.names.get(seat)
            if name is None or any(CARD_ID[c] in board for c in cards):
                continue
            pre = any(x[1] == seat and x[2] == 0 and isinstance(x[3], int) for x in o.history)
            v3 = calibrated_range(known, board, pre, line_labels(o, seat))
            b = _loglik(v3, cards)
            profile = book.profile_for(name)
            inputs = None
            if profile is not None:
                scaled = replace(profile, alphas=tuple((c, a * alpha_max) for c, a in profile.alphas))
                inputs = range_inputs(scaled, o, seat)
            base += b
            prof += _loglik(profile_range(known, board, *inputs), cards) if inputs else b
            n += 1
    return dict(n=n, v3=round(base / max(1, n), 4), profile=round(prof / max(1, n), 4),
                gain_per_hand=round((prof - base) / max(1, n), 4))


def line_scores(hands, book):
    pop = book.population
    base = prof = 0.0
    n = 0
    for h in hands:
        for street in (1, 2, 3):
            for seat, outcome in street_outcomes(h.actions, street).items():
                name = h.names.get(seat)
                if name is None or seat in h.exclude:
                    continue
                p0 = dict(pop['lines'][street])
                p0['fold'] = max(1e-4, 1 - sum(p0.values()))
                profile = book.profile_for(name)
                rates = dict(p0)
                if profile is not None:
                    for s, line, p, _ in profile.line_rates:
                        if s == street:
                            rates[line] = p
                    rates['fold'] = max(1e-4, 1 - sum(rates[k] for k in OUTCOMES if k != 'fold'))
                base -= log(max(1e-4, p0[outcome]))
                prof -= log(max(1e-4, rates[outcome]))
                n += 1
    return dict(n=n, logloss_population=round(base / max(1, n), 4), logloss_profile=round(prof / max(1, n), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--trace', type=Path, required=True)
    ap.add_argument('--train', type=float, default=.6)
    ap.add_argument('--select', type=float, default=.2)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    hands, parse = read_session(args.session, args.trace)
    a = int(len(hands) * args.train)
    b = int(len(hands) * (args.train + args.select))
    train, select, test = hands[:a], hands[a:b], hands[b:]
    sources = dict(session=str(args.session), session_sha256=file_sha256(args.session),
                   trace=str(args.trace), trace_sha256=file_sha256(args.trace),
                   module_sha256=file_sha256(REPO / 'poker' / 'opponent_ranges.py'))
    split = dict(train=[len(train), train[0].time, train[-1].time], select=[len(select), select[0].time, select[-1].time],
                 test=[len(test), test[0].time, test[-1].time])
    obs_train = observe(train)
    sel_lines = {str(k): line_scores(select, fit_book(obs_train, Shrinkage(lines=k))) for k in LINE_K}
    k_lines = min(LINE_K, key=lambda k: sel_lines[str(k)]['logloss_profile'])
    book_train = fit_book(obs_train, Shrinkage(lines=k_lines), meta=dict(sources, split='train', hands=len(train)))
    sel = {str(x): preflop_scores(select, book_train, x) for x in ALPHAS}
    best = max(ALPHAS, key=lambda x: sel[str(x)]['profile'])
    report = dict(schema=SCHEMA, sources=sources, parse=parse, split=split,
                  players_train=len(book_train.profiles),
                  select_preflop=sel, alpha_max_selected=best, select_lines=sel_lines, lines_k_selected=k_lines,
                  test=dict(preflop={str(x): preflop_scores(test, book_train, x) for x in ALPHAS},
                            full_range={str(x): full_range_scores(test, book_train, x) for x in (0.0, best, 1.0)},
                            lines=line_scores(test, book_train)))
    chosen = Shrinkage(alpha_max=best, lines=k_lines)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fit_book(obs_train, chosen, meta=dict(sources, split='train', hands=len(train))).save(args.out_dir / 'book-train.json')
    fit_book(observe(hands), chosen, meta=dict(sources, split='all', hands=len(hands))).save(args.out_dir / 'book-all.json')
    (args.out_dir / 'live-validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

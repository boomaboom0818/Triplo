"""Public ``PublicHand`` records from the OpenPoker client's session log and wire trace.

Only public information is read: ``hand_result`` action lists and ``shown_cards``
(cards the server exposed at showdown), seat names from wire ``player_action``
events and table snapshots, blinds from ``hand_start``, and the board as shown in
the hero's own decision observations. The hero's seat (the logging client) is
excluded from every profile, including its own shown cards. Hand ids are
deduplicated; a replayed or re-logged ``hand_result`` counts once.
"""
import json

from .opponent_ranges import PublicHand


def _records(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue        # a partially written last line of a live log


def _wire(record):
    m = record.get('message') if record.get('type') == 'wire' else record
    return m if isinstance(m, dict) else {}


def read_trace(path):
    """hand_id -> dict(names={seat: name}, bb=big blind, all_in={seat: 'raise'|'call'})."""
    hands = {}
    for record in _records(path):
        m = _wire(record)
        kind = m.get('type')
        events = [m]
        if kind == 'resync_response':
            events = list(m.get('replayed_events', []))
            snap = m.get('snapshot') or {}
            if snap.get('hand_id'):
                h = hands.setdefault(snap['hand_id'], dict(names={}, bb=None, all_in={}))
                for s in snap.get('seats', []):
                    if s.get('name') is not None and type(s.get('seat')) is int:
                        h['names'].setdefault(s['seat'], s['name'])
                if snap.get('big_blind'):
                    h['bb'] = h['bb'] or snap['big_blind']
        for e in events:
            hid = e.get('hand_id')
            if not hid:
                continue
            h = hands.setdefault(hid, dict(names={}, bb=None, all_in={}))
            if e.get('type') == 'hand_start':
                h['bb'] = (e.get('blinds') or {}).get('big_blind') or h['bb']
            elif e.get('type') == 'player_action' and type(e.get('seat')) is int:
                if e.get('name') is not None:
                    h['names'].setdefault(e['seat'], e['name'])
                if e.get('action') == 'all_in':
                    owed, delta = e.get('to_call_before'), e.get('contribution_delta')
                    h['all_in'][e['seat']] = ('call' if type(owed) is int and type(delta) is int and delta <= owed
                                              else 'raise')
    return hands


def read_session(session_path, trace_path, hero_names=('Triplo',)):
    """Chronological PublicHand list (deduplicated by hand id) plus parse counters."""
    trace = read_trace(trace_path)
    boards = {}
    results = []
    seen = set()
    stats = dict(results=0, duplicates=0, no_names=0, hands=0)
    for r in _records(session_path):
        if r.get('type') == 'decision':
            obs = r.get('observation') or {}
            board = tuple(obs.get('board') or ())
            if r.get('hand_id') and len(board) >= len(boards.get(r['hand_id'], ())):
                boards[r['hand_id']] = board
        elif r.get('type') == 'hand_result':
            stats['results'] += 1
            res = r.get('result') or {}
            hid = res.get('hand_id')
            if not hid or hid in seen:
                stats['duplicates'] += 1
                continue
            seen.add(hid)
            results.append((r.get('time', 0.0), r.get('seat'), res))
    hands = []
    for time, hero_seat, res in results:
        hid = res['hand_id']
        info = trace.get(hid, dict(names={}, bb=None, all_in={}))
        names = dict(info['names'])
        for w in res.get('winners', []):
            if type(w.get('seat')) is int and w.get('name'):
                names.setdefault(w['seat'], w['name'])
        exclude = {s for s, n in names.items() if n in hero_names}
        if type(hero_seat) is int:
            exclude.add(hero_seat)
        if not names:
            stats['no_names'] += 1
            continue
        bb = info['bb'] or 20
        actions = []
        for a in res.get('actions', []):
            street = ('preflop', 'flop', 'turn', 'river').index(a['street']) if a.get('street') in (
                'preflop', 'flop', 'turn', 'river') else None
            if street is None or type(a.get('seat')) is not int:
                continue
            kind = a.get('action')
            if kind == 'all_in':
                kind = info['all_in'].get(a['seat'], 'raise')
            if kind not in ('fold', 'check', 'call', 'raise'):
                continue
            amount = a.get('amount')
            actions.append((a['seat'], street, kind,
                            amount / bb if kind == 'raise' and isinstance(amount, (int, float)) else None))
        shown = {int(s): tuple(c) for s, c in (res.get('shown_cards') or {}).items()
                 if len(c) == 2 and int(s) not in exclude}
        board = boards.get(hid)
        hands.append(PublicHand(hid, names, actions, shown, board if board and len(board) == 5 else None,
                                time, frozenset(exclude)))
    hands.sort(key=lambda h: h.time)
    stats['hands'] = len(hands)
    return hands, stats

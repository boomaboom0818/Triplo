"""Offline forensic postflop audit for OpenPoker session + trace logs.

Preserves the private-hole-card boundary strictly: every decision diagnosis uses
only hero's own hole cards, public board/pot/stacks/history, and logged policy
metadata. Opponent hole cards appear *only* when selectively revealed at
showdown in ``hand_result.shown_cards``, and showdown summaries carry an
explicit selection-bias caveat.

Key capabilities:
  * Reconstructs per-hand stack nets (excluding unknown starts, duplicates, and
    unexplained stack changes/rebuys) with independent preflop-snapshot
    starting-stack crosschecks matching ``analyze_live.py``.
  * Audits history validity: flags unverified histories, malformed log rows,
    ``equity_pricing.ledger`` misses (e.g. cumulative half-BB rounding drift),
    and strict ``public_context.betting_context`` failures.
  * Ranks big-loss hands with full street-by-street decision traces, realized
    post-decision outcomes relative to folding (not expected values), and structured classification
    distinguishing genuine coolers/variance from testable leak hypotheses.
  * Quantifies big-pot profit drivers and feature-tag attribution so blanket
    aggression caps are never mistakenly recommended.
  * Stratifies flop/turn/river facing-bet decisions and folds by aggressor type,
    named opponent, sizing bucket, line type, hand class, and equity-vs-odds
    margin, without conflating high fold rates alone with exploitability.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from .equity_policy import private_strength
from .equity_pricing import draw_outs, ledger, strength_table
from .fast_eval import CARD_ID, evaluate
from .game import Observation
from .public_context import betting_context

CAT_NAMES = (
    'high_card', 'one_pair', 'two_pair', 'trips',
    'straight', 'flush', 'full_house', 'quads', 'straight_flush',
)
STREET_NAMES = {0: 'preflop', 1: 'flop', 2: 'turn', 3: 'river'}
SIZING_BUCKETS = ('<=0.40x', '0.40-0.65x', '0.65-0.90x', '0.90-1.25x', '1.25-2.00x', '>2.00x')
HAND_CLASSES = ('strong(2p+)', 'top_pair', 'non_tp_pair', 'strong_draw(8+)', 'gutshot(4-7)', 'air')
MARGIN_BUCKETS = ('<-0.10', '-0.10..0', '0..+0.05', '+0.05..+0.12', '>=+0.12')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sizing_bucket(frac):
    if frac <= 0.40:
        return '<=0.40x'
    if frac <= 0.65:
        return '0.40-0.65x'
    if frac <= 0.90:
        return '0.65-0.90x'
    if frac <= 1.25:
        return '0.90-1.25x'
    if frac <= 2.00:
        return '1.25-2.00x'
    return '>2.00x'


def margin_bucket(margin):
    if margin < -0.10:
        return '<-0.10'
    if margin < 0.0:
        return '-0.10..0'
    if margin < 0.05:
        return '0..+0.05'
    if margin < 0.12:
        return '+0.05..+0.12'
    return '>=+0.12'


def hand_class(hole_i, board_i, outs):
    strong, top_pair, pair = private_strength(hole_i, board_i)
    if strong:
        return 'strong(2p+)'
    if top_pair:
        return 'top_pair'
    if pair:
        return 'non_tp_pair'
    if outs >= 8:
        return 'strong_draw(8+)'
    if outs >= 4:
        return 'gutshot(4-7)'
    return 'air'


def line_type(obs_dict):
    st = obs_dict['street']
    hist = obs_dict['history']
    st_bets = [h for h in hist if h[2] == st and isinstance(h[3], int)]
    if not st_bets:
        return 'no_bet'
    agg = st_bets[-1][1]
    if len(st_bets) >= 2:
        if any(h[1] == obs_dict['position'] for h in st_bets):
            return 'facing_raise_to_hero'
        return 'facing_raise_multi'
    if st == 1:
        pre_r = [h[1] for h in hist if h[2] == 0 and isinstance(h[3], int)]
        return 'flop_cbet' if (pre_r and pre_r[-1] == agg) else 'flop_donk_or_lead'
    prev_bets = [h for h in hist if h[2] == st - 1 and isinstance(h[3], int)]
    if not prev_bets:
        return f'st{st}_probe_after_chk'
    if any(h[1] == agg for h in prev_bets):
        return f'st{st}_barrel'
    return f'st{st}_lead_vs_prev_bet'


def hero_invested_before_bb(obs_dict):
    """Hero's cumulative normalized chips committed before this decision, in BB."""
    pos = obs_dict['position']
    paid = 1 if pos == 0 else 2 if pos == 1 else 0
    street = 0
    street_bet = paid
    for _, p, st, act, _, call in obs_dict['history']:
        if st != street:
            street_bet = 0
            street = st
        if p != pos:
            continue
        if isinstance(act, int):
            delta = max(0, act - street_bet)
            paid += delta
            street_bet += delta
        elif act == 'call':
            paid += call
            street_bet += call
    return paid / 2.0


def _obs_from_dict(o):
    return Observation(
        o['player'], o['position'], tuple(o['hole']), tuple(o['board']),
        tuple(o['stacks']), tuple(o['active']), o['pot'], o['call'],
        o['street'], tuple(o['legal']), tuple(tuple(x) for x in o['history']),
    )


def _pos_to_seat_map(snapshot):
    """Replicate scripts/openpoker_client.py 6-max padded seat->position map."""
    seats = sorted((s for s in snapshot['seats'] if s.get('in_hand')), key=lambda s: s['seat'])
    dealer = snapshot['dealer_seat']
    seats = [s for s in seats if s['seat'] > dealer] + [s for s in seats if s['seat'] <= dealer]
    pad = 6 - len(seats)
    pos_to_name, pos_to_seat = {}, {}
    for i, s in enumerate(seats):
        p = i + pad if i >= 2 else i
        pos_to_name[p] = s.get('name', f"seat{s['seat']}")
        pos_to_seat[p] = s['seat']
    return pos_to_name, pos_to_seat


def _check_decision_history(dec):
    """Validate history flags, structural order, ledger(), and betting_context()."""
    issues = []
    if dec.get('history_verified') is not True:
        issues.append(f"history_unverified:{dec.get('history_reason')}")
    o = dec.get('observation')
    if not o:
        issues.append('missing_observation')
        return issues
    hist = o.get('history', [])
    prev_st = 0
    for row in hist:
        if len(row) != 6:
            issues.append('malformed_history_entry')
            break
        st = row[2]
        if st < prev_st or st > o.get('street', 0):
            issues.append('street_order_violation')
            break
        prev_st = st
    if o.get('street', 0) >= 1:
        obs = _obs_from_dict(o)
        if ledger(obs) is None:
            issues.append('ledger_mismatch')
        try:
            betting_context(obs)
        except ValueError as exc:
            issues.append(f'betting_context:{exc}')
    return issues


def _is_board_plays(hole_i, board_i):
    return len(board_i) == 5 and evaluate(hole_i + board_i) == evaluate(board_i)


def _board_scary_texture(board_i):
    """Public board danger tags: 4-to-a-flush or 4-to-a-straight."""
    tags = []
    suits = Counter(c & 3 for c in board_i)
    if suits and max(suits.values()) >= 4:
        tags.append('four_flush_board')
    elif suits and max(suits.values()) == 3:
        tags.append('three_flush_board')
    ranks = sorted({c >> 2 for c in board_i})
    # Check 4-card straight window (including wheel A-2-3-4-5)
    rank_set = set(ranks)
    if 12 in rank_set:
        rank_set.add(-1)
    for start in range(-1, 9):
        if sum(1 for r in range(start, start + 5) if r in rank_set) >= 4:
            tags.append('four_straight_board')
            break
    return tags


def classify_loss_hand(hand):
    """Distinguish genuine coolers/variance from concrete testable leak hypotheses.

    Uses public state + hero hole cards for leak tags; selectively revealed
    showdown cards inform the cooler vs leak label when present, without ever
    assuming hidden opponent cards were knowable at decision time.
    """
    decs = hand['decisions']
    leak_hypotheses = []
    cooler_signals = []

    for d in decs:
        o = d.get('observation')
        if not o or o['street'] < 1:
            continue
        st = o['street']
        act = d['action']
        ef = d.get('equity_fallback') or {}
        rs = ef.get('river_solver')
        hole_i = tuple(CARD_ID[c] for c in o['hole'])
        board_i = tuple(CARD_ID[c] for c in o['board'])
        strong, top_pair, pair = private_strength(hole_i, board_i)
        outs = draw_outs(hole_i, board_i)
        pct = strength_table(tuple(sorted(board_i)))[tuple(sorted(hole_i))]
        board_plays = _is_board_plays(hole_i, board_i)
        lt = line_type(o)
        pot_before = max(1, o['pot'] - o['call'])
        frac = o['call'] / pot_before if o['call'] > 0 else 0.0
        fish_s = set(d.get('fish_seats', []))
        opps = [i for i, a in enumerate(o['active']) if a and i != o['position']]
        all_fish = bool(opps) and all(i in fish_s for i in opps)

        # Hypothesis H1a: river_solver bet while playing the board
        if st == 3 and o['call'] == 0 and board_plays and act == 'raise' and rs:
            leak_hypotheses.append('H1_river_board_plays_bet')
        # Hypothesis H1b: river_solver check->bet bluffing air into calling stations
        if (st == 3 and o['call'] == 0 and all_fish and rs
                and rs.get('baseline') == 'call' and isinstance(rs.get('proposed'), int)):
            if not pair and not strong and (evaluate(hole_i + board_i) >> 20) < 4:
                leak_hypotheses.append('H1_river_solver_fish_air_bluff')
            elif not strong and not top_pair:
                leak_hypotheses.append('H1_river_solver_fish_thin_pair_bet')
            elif ef.get('fish_size'):
                leak_hypotheses.append('H1_river_solver_fish_size_inflated')
        # Hypothesis H1c: river_solver fold->call with pure air
        if (st == 3 and o['call'] > 0 and rs
                and rs.get('baseline') == 'fold' and rs.get('proposed') == 'call' and not pair and not strong
                and (evaluate(hole_i + board_i) >> 20) < 4):
            leak_hypotheses.append('H1_river_solver_air_hero_call')
        # Hypothesis H2: calling a river raise after hero bet with non-strong / capped hand
        if st == 3 and o['call'] > 0 and act == 'call' and lt == 'facing_raise_to_hero':
            if board_plays:
                leak_hypotheses.append('H2_river_raise_call_board_plays')
            elif not strong:
                leak_hypotheses.append('H2_river_raise_call_one_pair')
            elif pct < 0.85 and (frac >= 0.50 or o['call'] >= 100):
                leak_hypotheses.append('H2_river_raise_call_capped_strong')
        # Hypothesis H3: calling extreme flop/turn overbet (>=4x pot, >50 BB) without strong/draw
        if st in (1, 2) and o['call'] > 100 and act == 'call' and frac >= 4.0 and not strong and outs < 8:
            leak_hypotheses.append('H3_extreme_early_overbet_call_non_strong')
        # Hypothesis H4: folding top pair on river purely due to hardcoded >100 BB absolute cap
        if (st == 3 and o['call'] > 200 and act == 'fold' and top_pair
                and ef.get('equity', 0.0) - ef.get('standard_error', 0.0) >= ef.get('pot_odds', 1.0) + 0.05):
            leak_hypotheses.append('H4_river_100bb_cap_fold_good_price')
        # Secondary observation: multiway low-equity top-pair fish_raise
        if ef.get('fish_raise') and not strong and sum(o['active']) >= 3 and ef.get('equity', 1.0) < 0.55:
            leak_hypotheses.append('H5_multiway_low_eq_fish_raise_tp')

        # Cooler signals: hero got money in with genuinely strong hand / very high equity
        if strong and pct >= 0.90 and (act == 'raise' or (act == 'call' and ef.get('equity', 0) >= 0.60)):
            cooler_signals.append(f'{STREET_NAMES[st]}_strong_pct_{pct:.2f}')
        elif top_pair and pct >= 0.92 and outs >= 8 and act in ('raise', 'call'):
            cooler_signals.append(f'{STREET_NAMES[st]}_tp_combo_draw')

    # Preflop premium all-in cooler check
    if decs and all(d['observation']['street'] == 0 for d in decs):
        hole = decs[0]['observation']['hole']
        if hole[0][0] == hole[1][0] and hole[0][0] in ('A', 'K', 'Q', 'J', 'T'):
            cooler_signals.append('preflop_premium_pair_allin')

    # Deduplicate preserving order
    leak_hypotheses = list(dict.fromkeys(leak_hypotheses))
    cooler_signals = list(dict.fromkeys(cooler_signals))

    if leak_hypotheses and not cooler_signals:
        category = 'testable_leak_hypothesis'
    elif leak_hypotheses and cooler_signals:
        category = 'mixed_cooler_and_leak'
    elif cooler_signals:
        category = 'cooler_or_variance'
    else:
        category = 'standard_variance_or_unclassified'
    return category, leak_hypotheses, cooler_signals


def load_live_session(session_path, trace_path, *, hero_name='Triplo', default_bb=20):
    """Parse session.jsonl + trace.jsonl into measured hands and integrity stats."""
    session_path = Path(session_path)
    trace_path = Path(trace_path)
    events = []
    malformed_session = 0
    for line in session_path.open(encoding='utf-8'):
        try:
            events.append(json.loads(line))
        except ValueError:
            malformed_session += 1

    starts = {}
    acted = set()
    blinds_seen = set()
    seat_names = defaultdict(dict)
    pos_names_by_hand = {}
    pos_seat_by_hand = {}
    malformed_trace = 0
    for line in trace_path.open(encoding='utf-8'):
        try:
            m = json.loads(line)['message']
        except (ValueError, KeyError, TypeError):
            malformed_trace += 1
            continue
        h = m.get('hand_id')
        t = m.get('type')
        if t == 'player_action':
            if m.get('seat') is not None and m.get('name'):
                seat_names[h][m['seat']] = m['name']
            if m.get('name') == hero_name:
                acted.add(h)
        elif t == 'resync_response':
            s = m.get('snapshot', {})
            if s.get('big_blind') is not None:
                blinds_seen.add(s['big_blind'])
            for seat in s.get('seats', []):
                if seat.get('seat') is not None and seat.get('name'):
                    seat_names[h][seat['seat']] = seat['name']
            if h not in pos_names_by_hand and s.get('seats') and s.get('dealer_seat') is not None:
                in_hand = [x for x in s['seats'] if x.get('in_hand')]
                if 3 <= len(in_hand) <= 6:
                    pn, ps = _pos_to_seat_map(s)
                    pos_names_by_hand[h] = pn
                    pos_seat_by_hand[h] = ps
            if h not in starts and h not in acted and s.get('street') == 'preflop':
                hero = s.get('hero', {}).get('seat')
                for seat in s.get('seats', []):
                    if seat['seat'] == hero and seat.get('name') == hero_name:
                        starts[h] = (hero, seat['stack'] + seat.get('bet', 0))

    bb = next(iter(blinds_seen)) if len(blinds_seen) == 1 else default_bb
    decs_by_hand = defaultdict(list)
    for e in events:
        if e.get('type') == 'decision':
            decs_by_hand[e['hand_id']].append(e)

    hands = {}
    excluded = Counter()
    seen = set()
    prior = None
    comparisons = []
    methods = Counter()
    for e in events:
        if e.get('type') == 'table_joined':
            prior = None
        if e.get('type') != 'hand_result':
            continue
        r = e['result']
        h = r['hand_id']
        seat = e['seat']
        if h in seen:
            excluded['duplicate'] += 1
            continue
        seen.add(h)
        end = r.get('final_stacks', {}).get(str(seat))
        current = (r['table_id'], seat, end)
        start, method = None, None
        if prior and prior[:2] == current[:2] and prior[2] is not None:
            start = prior[2] if prior[2] else 5000
            method = 'consecutive_results'
        snap = starts.get(h)
        if snap and snap[0] == seat:
            if start is not None:
                comparisons.append(snap[1] - start)
            start, method = snap[1], 'preflop_snapshot'
        prior = current
        if start is None or end is None:
            excluded['unknown_start_or_not_dealt'] += 1
            continue
        paid = sum(p.get('amount', 0) for p in r.get('payouts', []) if p['seat'] == seat)
        net = end - start
        if net > paid or net < -start:
            excluded['unexplained_stack_change'] += 1
            continue
        methods[method] += 1
        hands[h] = dict(
            hand_id=h,
            time=e.get('time'),
            table_id=r.get('table_id'),
            seat=seat,
            start=start,
            end=end,
            paid=paid,
            net_chips=net,
            net_bb=net / float(bb),
            method=method,
            result=r,
            decisions=decs_by_hand.get(h, []),
            names=seat_names.get(h, {}),
            pos_names=pos_names_by_hand.get(h, {}),
            pos_seat=pos_seat_by_hand.get(h, {}),
        )

    integrity = dict(
        session_path=str(session_path),
        session_sha256=sha256_file(session_path),
        trace_path=str(trace_path),
        trace_sha256=sha256_file(trace_path),
        big_blind=bb,
        blinds_seen=sorted(blinds_seen),
        measured_hands=len(hands),
        excluded=dict(excluded),
        methods=dict(methods),
        matched_starts=len(comparisons),
        starting_stack_discrepancies={str(k): v for k, v in Counter(comparisons).items()},
        malformed_session_lines=malformed_session,
        malformed_trace_lines=malformed_trace,
    )
    return hands, integrity


def _summary_ci(values):
    n = len(values)
    if not n:
        return dict(n=0, net_bb=0.0, bb100=0.0, ci95=[0.0, 0.0])
    mu = statistics.mean(values) * 100.0
    se = (statistics.stdev(values) / math.sqrt(n) * 100.0) if n > 1 else 0.0
    return dict(
        n=n,
        net_bb=round(sum(values), 2),
        bb100=round(mu, 2),
        ci95=[round(mu - 1.96 * se, 2), round(mu + 1.96 * se, 2)],
    )


def _format_decision_trace(d, hand):
    o = d['observation']
    st = o['street']
    ef = d.get('equity_fallback') or {}
    rs = ef.get('river_solver')
    fish_s = set(d.get('fish_seats', []))
    st_raises = [h for h in o['history'] if h[2] == st and isinstance(h[3], int)]
    agg_pos = st_raises[-1][1] if st_raises else None
    agg_name = hand['pos_names'].get(agg_pos, f'pos{agg_pos}') if agg_pos is not None else None
    agg_tag = ('FISH' if agg_pos in fish_s else 'REG') if agg_pos is not None else None
    inv = hero_invested_before_bb(o)
    entry = dict(
        street=STREET_NAMES[st],
        action=d['action'],
        amount=d.get('amount'),
        decision_source=d.get('decision_source'),
        pot_bb=round(o['pot'] / 2.0, 2),
        call_bb=round(o['call'] / 2.0, 2),
        active_players=sum(o['active']),
        aggressor=agg_name,
        aggressor_type=agg_tag,
        invested_before_bb=round(inv, 2),
        post_decision_realized_bb=round(hand['net_bb'] + inv, 2),
        history_verified=d.get('history_verified'),
    )
    if st >= 1:
        hole_i = tuple(CARD_ID[c] for c in o['hole'])
        board_i = tuple(CARD_ID[c] for c in o['board'])
        strong, tp, pair = private_strength(hole_i, board_i)
        outs = draw_outs(hole_i, board_i)
        cat = CAT_NAMES[evaluate(hole_i + board_i) >> 20]
        pct = strength_table(tuple(sorted(board_i)))[tuple(sorted(hole_i))]
        pot_before = max(1, o['pot'] - o['call'])
        entry.update(
            board=list(o['board']),
            hand_category=cat,
            hand_class=hand_class(hole_i, board_i, outs),
            strong=strong,
            top_pair=tp,
            pair=pair,
            board_plays=_is_board_plays(hole_i, board_i),
            board_texture=_board_scary_texture(board_i),
            strength_pct=round(pct, 3),
            draw_outs=outs,
            line_type=line_type(o),
            bet_frac=round(o['call'] / pot_before, 2) if o['call'] > 0 else 0.0,
        )
    if 'equity' in ef:
        entry['equity'] = round(ef['equity'], 4)
        entry['standard_error'] = round(ef['standard_error'], 4)
        entry['pot_odds'] = round(ef['pot_odds'], 4)
    flags = [k for k in ('fish_size', 'fish_raise', 'flop_peel', 'turn_defend', 'deep_value') if ef.get(k)]
    if flags:
        entry['flags'] = flags
    if rs:
        entry['river_solver'] = dict(
            baseline=rs.get('baseline'),
            proposed=rs.get('proposed'),
            probability=round(rs.get('probability', 0.0), 4),
        )
    return entry


def audit_hands(hands, integrity, *, top_losses=30, min_loss_bb=30.0):
    """Run complete forensic postflop audit over reconstructed hands."""
    nets = [h['net_bb'] for h in hands.values()]
    overview = _summary_ci(nets)
    overview['net_chips'] = round(sum(h['net_chips'] for h in hands.values()), 1)
    overview['total_decisions'] = sum(len(h['decisions']) for h in hands.values())
    overview['postflop_decisions'] = sum(
        1 for h in hands.values() for d in h['decisions'] if d.get('observation', {}).get('street', 0) >= 1
    )

    # Outcome distribution (proves profit concentration in big pots)
    outcome_buckets = defaultdict(lambda: [0, 0.0])
    for nb in nets:
        if nb >= 100: k = 'win_ge_100bb'
        elif nb >= 30: k = 'win_30_to_100bb'
        elif nb > 0: k = 'win_0_to_30bb'
        elif nb == 0: k = 'even_0bb'
        elif nb > -30: k = 'loss_0_to_30bb'
        elif nb > -100: k = 'loss_30_to_100bb'
        else: k = 'loss_ge_100bb'
        outcome_buckets[k][0] += 1
        outcome_buckets[k][1] += nb
    overview['outcome_buckets'] = {
        k: dict(hands=outcome_buckets[k][0], net_bb=round(outcome_buckets[k][1], 2))
        for k in ('win_ge_100bb', 'win_30_to_100bb', 'win_0_to_30bb', 'even_0bb',
                  'loss_0_to_30bb', 'loss_30_to_100bb', 'loss_ge_100bb')
    }

    # History validity audit
    history_issues = Counter()
    flagged_history_hands = []
    for hid, hd in hands.items():
        hand_issues = Counter()
        for d in hd['decisions']:
            for iss in _check_decision_history(d):
                history_issues[iss] += 1
                hand_issues[iss] += 1
        if hand_issues:
            flagged_history_hands.append(dict(hand_id=hid, net_bb=round(hd['net_bb'], 2), issues=dict(hand_issues)))

    # Big-loss ranking & cooler vs leak classification
    loss_candidates = [hd for hd in hands.values() if hd['net_bb'] <= -abs(min_loss_bb)]
    loss_candidates.sort(key=lambda x: x['net_bb'])
    loss_class_summary = defaultdict(lambda: [0, 0.0])
    hypothesis_counts = defaultdict(lambda: [0, 0.0])
    ranked_losses = []
    for hd in loss_candidates:
        cat, leaks, coolers = classify_loss_hand(hd)
        loss_class_summary[cat][0] += 1
        loss_class_summary[cat][1] += hd['net_bb']
        for lk in leaks:
            hypothesis_counts[lk][0] += 1
            hypothesis_counts[lk][1] += hd['net_bb']
        if len(ranked_losses) < top_losses:
            decs = hd['decisions']
            shown = hd['result'].get('shown_cards', {})
            shown_named = {hd['names'].get(int(s), f'seat{s}'): cards for s, cards in shown.items()}
            ranked_losses.append(dict(
                hand_id=hd['hand_id'],
                net_bb=round(hd['net_bb'], 2),
                start_bb=round(hd['start'] / float(integrity['big_blind']), 1),
                hero_hole=list(decs[0]['observation']['hole']) if decs else None,
                final_board=list(decs[-1]['observation']['board']) if decs else [],
                classification=cat,
                leak_hypotheses=leaks,
                cooler_signals=coolers,
                shown_cards_selective=shown_named,
                decisions=[_format_decision_trace(d, hd) for d in decs],
            ))

    # Feature-tag & profit-driver attribution (wins + losses)
    tag_attr = defaultdict(lambda: [0, 0.0, 0, 0.0, 0, 0.0])
    hero_overbets = [0, 0.0, 0, 0]  # n, net, w, l
    for hd in hands.values():
        tags = set()
        had_overbet = False
        for d in hd['decisions']:
            o = d['observation']
            ef = d.get('equity_fallback') or {}
            for k in ('fish_size', 'fish_raise', 'flop_peel', 'turn_defend', 'deep_value'):
                if ef.get(k):
                    tags.add(k)
            if d.get('decision_source') == 'fish_preflop':
                tags.add('fish_preflop')
            if ef.get('river_solver'):
                rs = ef['river_solver']
                tags.add('river_solver')
                if o['call'] == 0 and rs.get('baseline') == 'call' and isinstance(rs.get('proposed'), int):
                    tags.add('river_solver_check_to_bet')
                elif o['call'] > 0 and rs.get('baseline') == 'fold' and rs.get('proposed') == 'call':
                    tags.add('river_solver_fold_to_call')
            if o['street'] >= 1 and d['action'] == 'raise' and d.get('amount') is not None:
                if (d['amount'] / (integrity['big_blind'] / 2.0)) / max(1, o['pot']) >= 2.0:
                    had_overbet = True
        nb = hd['net_bb']
        for tg in tags:
            s = tag_attr[tg]
            s[0] += 1; s[1] += nb
            if nb > 0: s[2] += 1; s[3] += nb
            elif nb < 0: s[4] += 1; s[5] += nb
        if had_overbet:
            hero_overbets[0] += 1; hero_overbets[1] += nb
            if nb > 0: hero_overbets[2] += 1
            elif nb < 0: hero_overbets[3] += 1

    # Facing-bet stratification by street (Flop, Turn, River)
    facing_bet = {}
    for st in (1, 2, 3):
        st_name = STREET_NAMES[st]
        by_agg_type = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0])  # n, fold, call, raise, hand_net, call_realized
        by_size = defaultdict(lambda: [0, 0, 0, 0])
        by_cls = defaultdict(lambda: [0, 0, 0, 0, 0.0])  # n, fold, call, raise, call_realized
        by_line = defaultdict(lambda: [0, 0, 0, 0, 0.0])
        by_margin = defaultdict(lambda: [0, 0, 0.0])  # folds, calls, call_realized
        by_opp = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0])  # n, fold, call, raise, hand_net, fish_cnt
        opp_showdowns = defaultdict(list)

        for hd in hands.values():
            shown = hd['result'].get('shown_cards', {})
            final_board = hd['decisions'][-1]['observation']['board'] if hd['decisions'] else []
            board5_i = tuple(CARD_ID[c] for c in final_board) if len(final_board) == 5 else None
            tbl5 = strength_table(tuple(sorted(board5_i))) if board5_i else None

            for d in hd['decisions']:
                o = d['observation']
                if o['street'] != st or o['call'] <= 0:
                    continue
                act = d['action']
                idx = 1 if act == 'fold' else 2 if act == 'call' else 3
                ef = d.get('equity_fallback') or {}
                fish_s = set(d.get('fish_seats', []))
                st_bets = [h for h in o['history'] if h[2] == st and isinstance(h[3], int)]
                agg = st_bets[-1][1] if st_bets else None
                agg_name = hd['pos_names'].get(agg, f'pos{agg}') if agg is not None else 'unknown'
                agg_tag = 'FISH' if agg in fish_s else 'REG'
                pot_before = max(1, o['pot'] - o['call'])
                frac = o['call'] / pot_before
                sb = sizing_bucket(frac)
                hole_i = tuple(CARD_ID[c] for c in o['hole'])
                board_i = tuple(CARD_ID[c] for c in o['board'])
                outs = draw_outs(hole_i, board_i)
                hc = hand_class(hole_i, board_i, outs)
                lt = line_type(o)
                inv = hero_invested_before_bb(o)
                realized = (hd['net_bb'] + inv) if act == 'call' else 0.0

                row = by_agg_type[agg_tag]
                row[0] += 1; row[idx] += 1; row[4] += hd['net_bb']; row[5] += realized
                by_size[sb][0] += 1; by_size[sb][idx] += 1
                by_cls[hc][0] += 1; by_cls[hc][idx] += 1; by_cls[hc][4] += realized
                by_line[lt][0] += 1; by_line[lt][idx] += 1; by_line[lt][4] += realized
                orow = by_opp[agg_name]
                orow[0] += 1; orow[idx] += 1; orow[4] += hd['net_bb']
                if agg_tag == 'FISH':
                    orow[5] += 1
                if 'equity' in ef and act in ('fold', 'call'):
                    mb = margin_bucket(ef['equity'] - ef['pot_odds'])
                    if act == 'fold':
                        by_margin[mb][0] += 1
                    else:
                        by_margin[mb][1] += 1
                        by_margin[mb][2] += realized

                if act == 'call' and tbl5 and agg is not None:
                    agg_seat = hd['pos_seat'].get(agg)
                    if agg_seat is not None and str(agg_seat) in shown:
                        vh = tuple(sorted(CARD_ID[c] for c in shown[str(agg_seat)]))
                        vpct = tbl5[vh]
                        vs, vtp, vp = private_strength(vh, board5_i)
                        vcls = 'strong' if vs else 'top_pair' if vtp else 'pair' if vp else 'air'
                        opp_showdowns[agg_name].append((vcls, vpct, realized))

        def _fmt4(d_map, order=None):
            keys = [k for k in order if k in d_map] if order else sorted(d_map, key=lambda k: -d_map[k][0])
            out = {}
            for k in keys:
                vals = d_map[k]
                n, f, c, r = vals[0], vals[1], vals[2], vals[3]
                rec = dict(n=n, fold=f, fold_pct=round(100.0 * f / n, 1), call=c, raise_n=r)
                if len(vals) >= 5:
                    rec['call_realized_bb'] = round(vals[4], 2)
                if len(vals) >= 6:
                    rec['hand_net_bb'] = round(vals[4], 2)
                    rec['call_realized_bb'] = round(vals[5], 2)
                out[k] = rec
            return out

        top_opps = []
        for name, (n, f, c, r, net, fn) in sorted(by_opp.items(), key=lambda x: -x[1][0])[:15]:
            sd = opp_showdowns.get(name, [])
            sd_summary = None
            if sd:
                sd_summary = dict(
                    called_showdowns=len(sd),
                    avg_opp_strength_pct=round(sum(x[1] for x in sd) / len(sd), 3),
                    opp_classes=dict(Counter(x[0] for x in sd)),
                    hero_call_realized_bb=round(sum(x[2] for x in sd), 2),
                    note='selective_showdown_only_when_hero_called',
                )
            top_opps.append(dict(
                opponent=name,
                type='FISH' if fn > n / 2 else 'REG',
                n=n, fold=f, fold_pct=round(100.0 * f / n, 1), call=c, raise_n=r,
                hand_net_bb=round(net, 2),
                showdown_evidence=sd_summary,
            ))

        facing_bet[st_name] = dict(
            by_aggressor_type=_fmt4(by_agg_type),
            by_sizing_bucket=_fmt4(by_size, SIZING_BUCKETS),
            by_hand_class=_fmt4(by_cls, HAND_CLASSES),
            by_line_type=_fmt4(by_line),
            by_equity_minus_odds={
                mb: dict(
                    folds=by_margin[mb][0],
                    calls=by_margin[mb][1],
                    call_realized_bb=round(by_margin[mb][2], 2),
                )
                for mb in MARGIN_BUCKETS
            },
            top_aggressors=top_opps,
        )

    # Focused leak-hypothesis evidence summary
    river_raise_calls = defaultdict(lambda: [0, 0, 0.0, 0.0])  # n, wins, realized, raw_net
    rsolv_check_to_bet = defaultdict(lambda: [0, 0.0, 0, 0])  # n, realized, wins, losses
    for hd in hands.values():
        for d in hd['decisions']:
            o = d['observation']
            if o['street'] != 3:
                continue
            ef = d.get('equity_fallback') or {}
            hole_i = tuple(CARD_ID[c] for c in o['hole'])
            board_i = tuple(CARD_ID[c] for c in o['board'])
            hc = hand_class(hole_i, board_i, 0)
            fish_s = set(d.get('fish_seats', []))
            inv = hero_invested_before_bb(o)
            realized = hd['net_bb'] + inv
            if o['call'] > 0 and d['action'] == 'call' and line_type(o) == 'facing_raise_to_hero':
                st_bets = [h for h in o['history'] if h[2] == 3 and isinstance(h[3], int)]
                agg = st_bets[-1][1] if st_bets else None
                tag = 'FISH' if agg in fish_s else 'REG'
                s = river_raise_calls[tag]
                s[0] += 1; s[1] += int(realized > 0); s[2] += realized; s[3] += hd['net_bb']
            rs = ef.get('river_solver')
            if o['call'] == 0 and rs and rs.get('baseline') == 'call' and isinstance(rs.get('proposed'), int):
                opps = [i for i, a in enumerate(o['active']) if a and i != o['position']]
                tag = 'FISH' if (opps and all(i in fish_s for i in opps)) else 'REG'
                s = rsolv_check_to_bet[f'{tag}|{hc}']
                s[0] += 1; s[1] += realized
                if hd['net_bb'] > 0: s[2] += 1
                elif hd['net_bb'] < 0: s[3] += 1

    return dict(
        schema='postflop-audit-v1',
        realized_metric_note='Observed final hand net plus chips invested before the decision; not expected value or a causal estimate of alternative actions. Multiple decisions from one hand are dependent.',
        private_boundary_policy='own_hole_cards_and_public_state_only; showdown_cards_selectively_revealed_post_hoc',
        integrity=integrity,
        overview=overview,
        history_audit=dict(
            issue_counts=dict(history_issues),
            flagged_hands_count=len(flagged_history_hands),
            sample_flagged_hands=flagged_history_hands[:20],
        ),
        profit_drivers=dict(
            hero_postflop_overbets_ge_2x=dict(
                hands=hero_overbets[0], net_bb=round(hero_overbets[1], 2),
                wins=hero_overbets[2], losses=hero_overbets[3],
            ),
            by_feature_tag={
                tg: dict(
                    hands=v[0], net_bb=round(v[1], 2), avg_bb=round(v[1] / v[0], 2),
                    wins=v[2], win_bb=round(v[3], 2), losses=v[4], loss_bb=round(v[5], 2),
                )
                for tg, v in sorted(tag_attr.items(), key=lambda x: -x[1][0])
            },
        ),
        big_losses=dict(
            threshold_bb=min_loss_bb,
            total_hands_ge_threshold=len(loss_candidates),
            classification_summary={
                k: dict(hands=v[0], net_bb=round(v[1], 2))
                for k, v in sorted(loss_class_summary.items())
            },
            leak_hypothesis_summary={
                k: dict(hands=v[0], net_bb=round(v[1], 2))
                for k, v in sorted(hypothesis_counts.items(), key=lambda x: x[1][1])
            },
            ranked_hands=ranked_losses,
        ),
        focused_hypotheses=dict(
            river_call_vs_raise={
                k: dict(n=v[0], wins=v[1], realized_vs_fold_bb=round(v[2], 2), raw_net_bb=round(v[3], 2))
                for k, v in sorted(river_raise_calls.items())
            },
            river_solver_check_to_bet={
                k: dict(n=v[0], realized_bb=round(v[1], 2), wins=v[2], losses=v[3])
                for k, v in sorted(rsolv_check_to_bet.items())
            },
        ),
        facing_bet_stratification=facing_bet,
    )


def format_markdown_report(report):
    """Render a concise, human-readable Markdown summary of an audit report."""
    ov = report['overview']
    integ = report['integrity']
    ha = report['history_audit']
    bl = report['big_losses']
    lines = [
        '# Offline Postflop Audit Report',
        '',
        report['realized_metric_note'],
        '',
        f"- **Measured hands**: {ov['n']} | **Net**: {ov['net_bb']:+.1f} BB ({ov['net_chips']:+.0f} chips) | "
        f"**Win rate**: {ov['bb100']:+.1f} BB/100 (95% CI {ov['ci95']})",
        f"- **Decisions**: {ov['total_decisions']} total ({ov['postflop_decisions']} postflop)",
        f"- **Integrity**: matched starts={integ['matched_starts']}, discrepancies={integ['starting_stack_discrepancies']}, "
        f"excluded={integ['excluded']}, malformed(session={integ['malformed_session_lines']}, trace={integ['malformed_trace_lines']})",
        f"- **History audit issues**: {ha['issue_counts']} ({ha['flagged_hands_count']} hands flagged)",
        f"- **Boundary**: `{report['private_boundary_policy']}`",
        '',
        '## Outcome Concentration (Why Blanket Aggression Caps Are Unsafe)',
        '',
        '| Bucket | Hands | Net BB |',
        '|---|---:|---:|',
    ]
    for k, v in ov['outcome_buckets'].items():
        lines.append(f"| `{k}` | {v['hands']} | {v['net_bb']:+.1f} |")

    ob = report['profit_drivers']['hero_postflop_overbets_ge_2x']
    lines += [
        '',
        f"- **Hero postflop bets/raises >= 2x pot**: {ob['hands']} hands, {ob['net_bb']:+.1f} BB ({ob['wins']}W / {ob['losses']}L)",
        '',
        '## Big Losses Classification (Coolers vs Testable Leak Hypotheses)',
        '',
        f"Hands with loss >= {bl['threshold_bb']} BB: **{bl['total_hands_ge_threshold']}**",
        '',
        '| Classification | Hands | Net BB |',
        '|---|---:|---:|',
    ]
    for k, v in bl['classification_summary'].items():
        lines.append(f"| `{k}` | {v['hands']} | {v['net_bb']:+.1f} |")

    lines += [
        '',
        '### Testable Leak Hypothesis Triggers Among Big Losses',
        '',
        '| Hypothesis | Hands | Net BB |',
        '|---|---:|---:|',
    ]
    for k, v in bl['leak_hypothesis_summary'].items():
        lines.append(f"| `{k}` | {v['hands']} | {v['net_bb']:+.1f} |")

    lines += [
        '',
        '## Turn & River Facing-Bet Stratification',
    ]
    for st_name in ('turn', 'river'):
        sec = report['facing_bet_stratification'][st_name]
        lines += [
            '',
            f'### {st_name.capitalize()} Facing Bet — By Hand Class',
            '',
            '| Hand Class | N | Fold | Fold % | Call | Raise | Call realized outcome vs fold (BB) |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for hc, v in sec['by_hand_class'].items():
            lines.append(
                f"| `{hc}` | {v['n']} | {v['fold']} | {v['fold_pct']:.1f}% | {v['call']} | {v['raise_n']} | {v['call_realized_bb']:+.1f} |"
            )
        lines += [
            '',
            f'### {st_name.capitalize()} Facing Bet — By Line Type',
            '',
            '| Line Type | N | Fold | Fold % | Call | Raise | Call realized outcome vs fold (BB) |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for lt, v in sec['by_line_type'].items():
            lines.append(
                f"| `{lt}` | {v['n']} | {v['fold']} | {v['fold_pct']:.1f}% | {v['call']} | {v['raise_n']} | {v['call_realized_bb']:+.1f} |"
            )

    lines += [
        '',
        '## Top 15 Biggest Losses',
        '',
        '| # | Hand | Net BB | Class | Leak Hypotheses | Cooler Signals |',
        '|---:|---|---:|---|---|---|',
    ]
    for i, h in enumerate(bl['ranked_hands'][:15], 1):
        lines.append(
            f"| {i} | `{h['hand_id'][:8]}` | {h['net_bb']:+.1f} | `{h['classification']}` | "
            f"{', '.join(h['leak_hypotheses']) or '-'} | {', '.join(h['cooler_signals']) or '-'} |"
        )
    return '\n'.join(lines) + '\n'

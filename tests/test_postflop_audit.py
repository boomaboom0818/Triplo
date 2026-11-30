"""Tests for poker.postflop_audit (stack reconstruction, history flags, cooler vs leak classification)."""
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from poker.postflop_audit import (
    audit_hands,
    classify_loss_hand,
    format_markdown_report,
    hero_invested_before_bb,
    load_live_session,
)
from scripts.postflop_audit import main as audit_cli_main


def _write_jsonl(path, rows):
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def _make_synthetic_logs(tmp_path):
    """Create a minimal synthetic session.jsonl + trace.jsonl covering:
    - Hand 1: valid big-loss testable leak (H3 extreme 50x pot turn overbet call with 2nd pair)
    - Hand 2: valid big-loss cooler (strong set/flush getting outdrawn, pct >= 0.90)
    - Hand 3: unverified history flag
    - Hand 4: excluded hand (unexplained stack jump / rebuy)
    - Hand 5: valid win with river_solver check->bet air bluff vs fish (loss) and river raise call
    """
    session = []
    trace = []

    def add_preflop_snap(hid, hero_stack, dealer=4):
        trace.append({
            'type': 'wire',
            'message': {
                'type': 'resync_response',
                'hand_id': hid,
                'snapshot': {
                    'street': 'preflop',
                    'dealer_seat': dealer,
                    'big_blind': 20,
                    'hero': {'seat': 5},
                    'seats': [
                        {'seat': 0, 'name': 'vill0', 'stack': 5000, 'bet': 10, 'in_hand': True, 'folded': False},
                        {'seat': 1, 'name': 'vill1', 'stack': 5000, 'bet': 20, 'in_hand': True, 'folded': False},
                        {'seat': 5, 'name': 'Triplo', 'stack': hero_stack, 'bet': 0, 'in_hand': True, 'folded': False},
                    ],
                },
            },
        })

    session.append({'time': 1000.0, 'type': 'table_joined', 'table_id': 't1', 'seat': 5})

    # Hand 1: H3 extreme overbet call on turn (-276 BB)
    h1 = 'hand-0001-extreme-ob'
    add_preflop_snap(h1, 10000)
    session.append({
        'time': 1001.0, 'type': 'decision', 'hand_id': h1, 'seat': 5, 'street': 2,
        'active': 2, 'covered': False, 'decision_source': 'equity_fallback',
        'action': 'call', 'amount': None, 'history_verified': True, 'history_reason': 'verified',
        'fish_seats': [],
        'equity_fallback': {'equity': 0.64, 'standard_error': 0.03, 'pot_odds': 0.495, 'samples': 256},
        'observation': {
            'player': 5, 'position': 5, 'hole': ['Qc', 'Kd'], 'board': ['Ah', 'Ks', '2h', '2c'],
            'stacks': [0, 0, 200, 200, 200, 495], 'active': [False, True, False, False, False, True],
            'pot': 558, 'call': 547, 'street': 2, 'legal': ['call', 'fold'],
            'history': [
                [5, 5, 0, 5, 3, 2], [0, 0, 0, 'fold', 8, 4], [1, 1, 0, 'call', 8, 3],
                [1, 1, 1, 'call', 11, 0], [5, 5, 1, 'call', 11, 0],
                [1, 1, 2, 547, 11, 0],
            ],
        },
    })
    session.append({
        'time': 1002.0, 'type': 'hand_result', 'seat': 5,
        'result': {
            'table_id': 't1', 'hand_id': h1, 'payouts': [],
            'final_stacks': {'0': 4990, '1': 10520, '5': 4480},
            'shown_cards': {'1': ['9h', '2s'], '5': ['Qc', 'Kd']},
            'winners': [{'seat': 1, 'name': 'vill1', 'amount': 11040, 'hand_description': 'Three of a kind'}],
        },
    })

    # Hand 2: Cooler (set of Kings on K-7-2 flop getting beat by Aces, -100 BB)
    h2 = 'hand-0002-cooler'
    add_preflop_snap(h2, 4480)
    session.append({
        'time': 1003.0, 'type': 'decision', 'hand_id': h2, 'seat': 5, 'street': 1,
        'active': 2, 'covered': False, 'decision_source': 'equity_fallback',
        'action': 'raise', 'amount': 2000, 'history_verified': True, 'history_reason': 'verified',
        'fish_seats': [1],
        'equity_fallback': {'equity': 0.94, 'standard_error': 0.01, 'pot_odds': 0.0, 'samples': 256, 'deep_value': True},
        'observation': {
            'player': 5, 'position': 5, 'hole': ['Ks', 'Kh'], 'board': ['Kd', '7c', '2s'],
            'stacks': [0, 195, 200, 200, 200, 219], 'active': [False, True, False, False, False, True],
            'pot': 11, 'call': 0, 'street': 1, 'legal': ['call', 6, 11, 195],
            'history': [
                [5, 5, 0, 5, 3, 2], [0, 0, 0, 'fold', 8, 4], [1, 1, 0, 'call', 8, 3],
                [1, 1, 1, 'call', 11, 0],
            ],
        },
    })
    session.append({
        'time': 1004.0, 'type': 'hand_result', 'seat': 5,
        'result': {
            'table_id': 't1', 'hand_id': h2, 'payouts': [],
            'final_stacks': {'0': 4990, '1': 12520, '5': 2480},
            'shown_cards': {'1': ['Ad', 'Ac'], '5': ['Ks', 'Kh']},
            'winners': [{'seat': 1, 'name': 'vill1', 'amount': 4000, 'hand_description': 'Full house'}],
        },
    })

    # Hand 3: Unverified history decision (small fold, -5 BB)
    h3 = 'hand-0003-unverified'
    add_preflop_snap(h3, 2480)
    session.append({
        'time': 1005.0, 'type': 'decision', 'hand_id': h3, 'seat': 5, 'street': 3,
        'active': 2, 'covered': False, 'decision_source': 'equity_fallback',
        'action': 'fold', 'amount': None, 'history_verified': False, 'history_reason': 'gap',
        'fish_seats': [],
        'equity_fallback': {'equity': 0.20, 'standard_error': 0.03, 'pot_odds': 0.33, 'samples': 256},
        'observation': {
            'player': 5, 'position': 5, 'hole': ['8c', '7d'], 'board': ['As', 'Kc', 'Qd', '2s', '3h'],
            'stacks': [0, 190, 200, 200, 200, 119], 'active': [False, True, False, False, False, True],
            'pot': 21, 'call': 10, 'street': 3, 'legal': ['call', 'fold'],
            'history': [[1, 1, 3, 10, 11, 0]],
        },
    })
    session.append({
        'time': 1006.0, 'type': 'hand_result', 'seat': 5,
        'result': {
            'table_id': 't1', 'hand_id': h3, 'payouts': [],
            'final_stacks': {'0': 4990, '1': 12620, '5': 2380},
            'shown_cards': {},
            'winners': [{'seat': 1, 'name': 'vill1', 'amount': 210, 'hand_description': None}],
        },
    })

    # Hand 4: Excluded hand (rebuy / unexplained stack gain without payout)
    h4 = 'hand-0004-rebuy'
    add_preflop_snap(h4, 2380)
    session.append({
        'time': 1007.0, 'type': 'hand_result', 'seat': 5,
        'result': {
            'table_id': 't1', 'hand_id': h4, 'payouts': [],
            'final_stacks': {'0': 4990, '1': 12620, '5': 5000},
            'shown_cards': {},
            'winners': [],
        },
    })

    sess_p = tmp_path / 'session.jsonl'
    trace_p = tmp_path / 'trace.jsonl'
    _write_jsonl(sess_p, session)
    _write_jsonl(trace_p, trace)
    return sess_p, trace_p


def test_audit_reconstructs_excludes_flags_and_classifies(tmp_path):
    sess_p, trace_p = _make_synthetic_logs(tmp_path)
    hands, integrity = load_live_session(sess_p, trace_p)

    # Hand 4 must be excluded as unexplained_stack_change
    assert integrity['measured_hands'] == 3
    assert integrity['excluded']['unexplained_stack_change'] == 1
    assert 'hand-0004-rebuy' not in hands
    assert integrity['starting_stack_discrepancies'] == {'0': 3}

    report = audit_hands(hands, integrity, top_losses=10, min_loss_bb=30.0)
    assert report['overview']['n'] == 3
    assert report['overview']['net_bb'] == -381.0

    # History audit must flag unverified hand 3
    issues = report['history_audit']['issue_counts']
    assert issues.get('history_unverified:gap', 0) == 1
    assert report['history_audit']['flagged_hands_count'] >= 1

    # Classification distinguishes testable leak (H1) from cooler (H2)
    ranked = {h['hand_id']: h for h in report['big_losses']['ranked_hands']}
    assert ranked['hand-0001-extreme-ob']['classification'] == 'testable_leak_hypothesis'
    assert 'H3_extreme_early_overbet_call_non_strong' in ranked['hand-0001-extreme-ob']['leak_hypotheses']
    assert ranked['hand-0002-cooler']['classification'] == 'cooler_or_variance'
    assert ranked['hand-0002-cooler']['leak_hypotheses'] == []

    # Turn/river stratification includes river fold
    river_cls = report['facing_bet_stratification']['river']['by_hand_class']
    assert river_cls['air']['fold'] == 1
    assert river_cls['air']['fold_pct'] == 100.0

    # Markdown renders cleanly
    md = format_markdown_report(report)
    assert 'Offline Postflop Audit Report' in md
    assert 'hand-000' in md


def test_hero_invested_before_bb_tracks_preflop_and_postflop():
    obs = {
        'position': 5,
        'history': [
            [5, 5, 0, 5, 3, 2],       # raise to 5 (2.5 BB)
            [1, 1, 0, 'call', 8, 3],
            [1, 1, 1, 6, 11, 0],
            [5, 5, 1, 'call', 17, 6],  # call 6 (3.0 BB)
        ],
    }
    assert hero_invested_before_bb(obs) == 5.5


def test_audit_cli_writes_json_and_markdown(tmp_path):
    sess_p, trace_p = _make_synthetic_logs(tmp_path)
    out_json = tmp_path / 'out.json'
    out_md = tmp_path / 'out.md'
    rc = audit_cli_main([
        '--session', str(sess_p),
        '--trace', str(trace_p),
        '--out', str(out_json),
        '--markdown', str(out_md),
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists()
    data = json.loads(out_json.read_text(encoding='utf-8'))
    assert data['schema'] == 'postflop-audit-v1'
    assert 'own_hole_cards_and_public_state_only' in data['private_boundary_policy']

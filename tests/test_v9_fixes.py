"""Opt-in v9 fixes: --guard-price-cap, --threebet-discipline, --heads-up-guard.

Heads-up snapshots mirror the shapes in the live v9 trace logs (names replaced):
OpenPoker's dealer posts the big blind in two-player hands, empty seats carry
no ``in_hand``/``folded`` flags, and the hero may be 'away' while still seated.
"""
import asyncio
from copy import deepcopy
import json
import time
from types import SimpleNamespace

import pytest

from poker.equity_policy import PressureGuard
from poker.game import Observation
from poker.openpoker_history import PublicHistory
from poker.threebet_discipline import ThreeBetDiscipline
from scripts import openpoker_client as client
from scripts import openpoker_strong
from scripts.openpoker_client import decision, safe_action
from poker.opponent_strength import OpponentField
from scripts.openpoker_strong import StrongAvoider

# --- PressureGuard price cap ------------------------------------------------

# UTG opens to 2.5 BB, hero 3-bets to 7.5 BB on the button, UTG 4-bets to 20 BB.
FOUR_BET = ((2, 2, 0, 5, 3, 2), (3, 3, 0, 'fold', 8, 5), (4, 4, 0, 'fold', 8, 5), (5, 5, 0, 15, 8, 5),
            (0, 0, 0, 'fold', 23, 14), (1, 1, 0, 'fold', 23, 13), (2, 2, 0, 40, 23, 10))


def facing_four_bet(hole=('9h', '9d'), call=25, pot=63):
    return Observation(5, 5, hole, (), (500,) * 6, (False, False, True, False, False, True), pot, call, 0,
                       ('call', 'fold', 100, 485), FOUR_BET)


class FoldingFallback:
    defend_3bet = True

    def act(self, o):
        return 'fold'

    def _preflop_commit_limit(self, o, score):
        return 0


def test_price_cap_keeps_learned_continuation_only_below_the_cap():
    o = facing_four_bet()                         # price 25 / 88 = .284
    assert PressureGuard().price_cap is None
    assert PressureGuard().act(o, 'call', FoldingFallback()) == 'fold'
    capped = PressureGuard(price_cap=.30)
    assert capped.act(o, 'call', FoldingFallback()) == 'call'
    assert capped.act(o, 100, FoldingFallback()) == 'call'        # a capped raise only calls
    assert capped.act(o, 'fold', FoldingFallback()) == 'fold'
    assert capped.price_capped == 2
    assert PressureGuard(price_cap=.25).act(o, 'call', FoldingFallback()) == 'fold'
    with pytest.raises(ValueError):
        PressureGuard(price_cap=1.5)


# --- 3-bet discipline -------------------------------------------------------

OPEN = ((2, 2, 0, 5, 3, 2), (3, 3, 0, 'fold', 8, 5), (4, 4, 0, 'fold', 8, 5))


def facing_open(hole):
    return Observation(5, 5, hole, (), (500,) * 6, (True, True, True, False, False, True), 8, 5, 0,
                       ('call', 'fold', 15, 20, 500), OPEN)


class Fallback:
    def __init__(self, fish=()):
        self.fish_seats = set(fish)

    def is_fish(self, i):
        return i in self.fish_seats


class Inner:
    def __init__(self, action, fish=(), row=None):
        self.action, self.fallback = action, Fallback(fish)
        if row is not None:
            self.sums, self.visits, self.min_visits = {'k': row}, {'k': 64}, 64
            self.key = lambda o: 'k'

    def act(self, o):
        return self.action


def test_light_threebet_only_against_fish_openers():
    weak = facing_open(('7s', '4s'))
    assert ThreeBetDiscipline(Inner(15)).act(weak) == 'fold'
    assert ThreeBetDiscipline(Inner(15, fish={2})).act(weak) == 15        # fish opener: unchanged
    assert ThreeBetDiscipline(Inner(15)).act(facing_open(('As', 'Kd'))) == 15   # value 3-bet kept
    assert ThreeBetDiscipline(Inner(15)).act(facing_open(('Kh', 'Qd'))) == 'call'  # top 25%: flat
    assert ThreeBetDiscipline(Inner('call')).act(weak) == 'call'          # only raises are touched
    assert ThreeBetDiscipline(Inner(15), restrict_light=False).act(weak) == 15


def test_value_threshold_only_cuts_hands_below_it():
    trash = ThreeBetDiscipline(Inner(15), value_chen=5)
    assert trash.act(facing_open(('Ks', '3d'))) == 'fold'      # Chen 3: cut
    assert trash.act(facing_open(('Kh', 'Jd'))) == 15          # Chen 7: kept at threshold 5
    assert trash.act(facing_open(('Ah', '5d'))) == 15          # Chen 5: kept


def test_light_threebet_uses_learned_fold_call_mixture_deterministically():
    weak = facing_open(('8d', '6c'))
    folds_only = ThreeBetDiscipline(Inner(15, row=[0., .7, .3, 0., 0.]))
    assert folds_only.act(weak) == 'fold' and folds_only.overrides == 1
    calls_only = ThreeBetDiscipline(Inner(15, row=[.4, 0., .6, 0., 0.]))
    assert calls_only.act(weak) == 'call'
    mixed = ThreeBetDiscipline(Inner(15, row=[.3, .3, .4, 0., 0.]))
    assert len({mixed.act(weak) for _ in range(5)}) == 1


def test_value_continue_calls_a_fair_four_bet():
    o = facing_four_bet()
    on = dict(continue_value=True, continue_price=.40)
    assert ThreeBetDiscipline(Inner('fold'), **on).act(o) == 'call'
    assert ThreeBetDiscipline(Inner('fold')).act(o) == 'fold'                  # off by default
    assert ThreeBetDiscipline(Inner('fold', fish={2}), **on).act(o) == 'fold'  # fish opener: unchanged
    assert ThreeBetDiscipline(Inner('fold'), **on).act(facing_four_bet(('7s', '4s'))) == 'fold'
    assert ThreeBetDiscipline(Inner('fold'), continue_value=True,
                              continue_price=.25).act(o) == 'fold'             # price .284 too high


# --- Heads-up translation ---------------------------------------------------

EMPTY = [dict(seat=i, stack=0, bet=0, status='empty', is_pro=False) for i in range(6)]


def hu_snapshot(dealer=1, hero=0, hero_bet=10, opp_bet=20, valid=None, hero_status='active'):
    """Two-player preflop turn as logged live: the dealer posts the big blind."""
    opp = 1 - hero if hero in (0, 1) else 0
    seats = deepcopy(EMPTY)
    seats[hero].update(name='Hero', stack=5000 - hero_bet, bet=hero_bet, status=hero_status,
                       in_hand=True, folded=False)
    seats[opp].update(name='Villain', stack=2976 - opp_bet, bet=opp_bet, status='active',
                      in_hand=True, folded=False)
    call = opp_bet - hero_bet
    valid = valid or ([dict(action='fold')] + ([dict(action='call', amount=call)] if call else
                                               [dict(action='check')])
                      + [dict(action='raise', min=opp_bet + 20, max=5000), dict(action='all_in', amount=5000)])
    return dict(table_id='T', hand_id='h1', table_seq=29, street='preflop', dealer_seat=dealer,
                small_blind=10, big_blind=20, pot=hero_bet + opp_bet, actor_seat=hero, board=[],
                to_call=call, seats=seats,
                hero=dict(seat=hero, hole_cards=['Ts', '6d'], turn_token='tok', valid_actions=valid))


class Spy:
    abstraction = 'texture-buckets-v2'

    class Rows:
        def get(self, key): return [1]
    sums = Rows()

    def __init__(self):
        self.seen = []

    def act(self, o):
        self.seen.append(o)
        return 'call'


def test_two_player_hand_is_rejected_without_the_flag():
    with pytest.raises(ValueError):
        decision(hu_snapshot(), Spy())


def test_two_player_hand_maps_to_blind_versus_blind():
    spy = Spy()
    a = decision(hu_snapshot(), spy, heads_up=True)                # hero small blind, first to act
    o = spy.seen[-1]
    assert a['action'] == 'call' and a['turn_token'] == 'tok'
    assert o.position == 0 and o.active == (True, True, False, False, False, False)
    assert o.stacks == (499, 296, 200, 200, 200, 200) and o.pot == 3 and o.call == 1
    assert decision.last['heads_up']
    # Hero is the dealer, so the big blind, facing a completed small blind: check is free.
    s = hu_snapshot(dealer=0, hero=0, hero_bet=20, opp_bet=20, hero_status='away')
    a = decision(s, spy, heads_up=True)
    assert spy.seen[-1].position == 1 and spy.seen[-1].call == 0 and a['action'] == 'check'
    # Non-adjacent seats (0 and 3, dealer 3): the dealer is still the big blind.
    s = hu_snapshot(dealer=3, hero=0, hero_bet=10, opp_bet=20)
    s['seats'][3], s['seats'][1] = dict(s['seats'][1], seat=3), deepcopy(EMPTY[1])
    decision(s, spy, heads_up=True)
    assert spy.seen[-1].position == 0


def test_heads_up_history_replays_into_six_max_embedding():
    events = [dict(type='hand_start', table_id='T', hand_id='h1', table_seq=1, dealer_seat=1,
                   blinds=dict(small_blind=10, big_blind=20)),
              dict(type='player_action', table_id='T', hand_id='h1', table_seq=3, seat=0, street='preflop',
                   action='call', amount=10, pot=40, stack=4970, contribution_delta=10, pot_before=30,
                   to_call_before=10)]
    snap = hu_snapshot(dealer=1, hero=1, hero_bet=20, opp_bet=20)
    snap['seats'][0].update(stack=4970)
    snap['seats'][1].update(stack=2956)
    snap['actor_seat'] = 1
    response = dict(snapshot=snap, to_table_seq=snap['table_seq'], replayed_events=events)
    history, complete = PublicHistory().resync(response)
    assert not complete and history == ()
    history, complete = PublicHistory(min_players=2).resync(response)
    assert complete
    assert [h[3] for h in history] == ['fold'] * 4 + ['call'] and history[-1][:3] == (0, 0, 0)
    spy = Spy()
    decision(snap, spy, history, complete, heads_up=True)
    assert spy.seen[-1].position == 1 and spy.seen[-1].history == history


def test_full_v9_stack_answers_every_logged_heads_up_shape():
    pytest.importorskip('numpy')
    from poker.equity_pricing import VERSION_V5, make_fallback
    from poker.fish_preflop import FishPreflop
    from poker.history_cfr import HistoryPolicy
    policy = HistoryPolicy(dict(sums={}, visits={}, stack_bb=100, decision_guard='equity-pressure-v1'))
    policy.fallback = make_fallback(VERSION_V5, stack_press=True, solve_river=True, deep_value=True,
                                    defend_3bet=True, flop_peel=True, turn_defend=True, **client.FISH_EXPLOIT)
    policy = ThreeBetDiscipline(FishPreflop(policy, steal=False))
    policy.pressure_guard.price_cap = .25
    shapes = [hu_snapshot(), hu_snapshot(dealer=0, hero=0, hero_bet=20, opp_bet=20),
              hu_snapshot(dealer=0, hero=0, hero_bet=20, opp_bet=60), hu_snapshot(dealer=0, hero=1, hero_bet=10)]
    for s in shapes:
        offered = {a['action'] for a in s['hero']['valid_actions']}
        a = decision(s, policy, (), False, heads_up=True)
        assert a['action'] in offered and decision.last['decision_source'] != 'safe_fallback'


def test_safe_action_checks_when_free_else_folds():
    s = hu_snapshot(dealer=0, hero=0, hero_bet=20, opp_bet=20)
    assert safe_action(s, 'x')['action'] == 'check'
    a = safe_action(hu_snapshot(), 'x')
    assert a['action'] == 'fold' and a['turn_token'] == 'tok' and a['hand_id'] == 'h1'
    assert decision.last['decision_source'] == 'safe_fallback'


# --- Run loop: a turn is never left to time out ------------------------------

class Broken(Spy):
    def act(self, o):
        raise RuntimeError('policy bug')


def run_turn(monkeypatch, tmp_path, snapshot, policy, heads_up):
    websockets = pytest.importorskip('websockets.asyncio.client')
    monkeypatch.setattr(client, 'active_game', lambda _: dict(playing=True, table_id='T', seat=0))
    sent = []

    async def messages():
        yield json.dumps(dict(type='connected', name='Hero'))
        yield json.dumps(dict(type='resync_response', table_id='T', snapshot=snapshot,
                              to_table_seq=snapshot['table_seq'], replayed_events=[]))
        yield json.dumps(dict(type='season_ended'))

    class Socket:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def send(self, message): sent.append(json.loads(message))
        def __aiter__(self): return messages()
    monkeypatch.setattr(websockets, 'connect', lambda *a, **k: Socket())
    log = tmp_path / 'session.jsonl'
    args = SimpleNamespace(stop_on_season_end=True, auto_rebuy=False, buy_in=5000, log=log,
                           heads_up_guard=heads_up)
    asyncio.run(client.run(args, policy, 'test-key'))
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [m for m in sent if m['type'] == 'action'], [r for r in rows if r['type'] == 'decision']


def test_heads_up_turn_is_answered_only_with_the_flag(monkeypatch, tmp_path):
    actions, _ = run_turn(monkeypatch, tmp_path, hu_snapshot(), Spy(), heads_up=False)
    assert actions == []                                  # v9: logged, nothing sent, server times out
    actions, rows = run_turn(monkeypatch, tmp_path, hu_snapshot(), Spy(), heads_up=True)
    assert [a['action'] for a in actions] == ['call']
    assert rows[-1]['heads_up']


def test_untranslatable_turn_sends_check_or_fold(monkeypatch, tmp_path):
    bad = hu_snapshot(dealer=0, hero=0, hero_bet=20, opp_bet=20)
    del bad['seats'][1]['folded']                         # incomplete fold flags
    actions, rows = run_turn(monkeypatch, tmp_path, bad, Spy(), heads_up=True)
    assert [a['action'] for a in actions] == ['check']
    assert rows[-1]['decision_source'] == 'safe_fallback'
    actions, _ = run_turn(monkeypatch, tmp_path, hu_snapshot(), Broken(), heads_up=True)
    assert [a['action'] for a in actions] == ['fold']
    three = hu_snapshot()                                 # three-handed: v9 translates it
    three['seats'][2].update(name='C', stack=5000, status='active', in_hand=True, folded=True)
    with pytest.raises(RuntimeError):                     # v9 behavior without the flag is unchanged
        run_turn(monkeypatch, tmp_path, three, Broken(), heads_up=False)
    actions, _ = run_turn(monkeypatch, tmp_path, three, Broken(), heads_up=True)
    assert [a['action'] for a in actions] == ['fold']


# --- Leaving tables that shrink to heads-up ----------------------------------

def avoider(leave_heads_up=True):
    a = StrongAvoider('leave', leave_heads_up=leave_heads_up)
    a.hero, a.field, a.field_time = 'hero', OpponentField([]), time.monotonic()
    a.seated('T')
    a.hero_seat, a.hero_stack = 3, 5000
    a.live = {3: 'hero', 0: 'a', 1: 'b'}
    return a


def test_heads_up_table_is_left_after_it_shrinks():
    a = avoider()
    assert a.check('hand_result', 5000) is None
    a.left(dict(seat=1))
    found = a.check('player_left', 5000)
    assert found['leave'] and found['reason'] == 'heads-up' and found['opponents'] == ['a']
    assert a.check('table_joined', 5000) is None          # a table still filling is given a hand
    a.field = None                                        # no leaderboard needed
    assert a.check('hand_result', 5000)['leave']
    a.hero_stack = 100
    assert a.check('hand_result', 5000)['reason'] == 'buy-in not covered by stack'
    off = avoider(False)
    off.left(dict(seat=1))
    assert off.check('player_left', 5000) is None and off.check('hand_result', 5000) is None


def test_player_left_triggers_heads_up_leave_in_run_loop(monkeypatch, tmp_path):
    websockets = pytest.importorskip('websockets.asyncio.client')

    def refresh(self):
        self.field, self.field_time = OpponentField([]), time.monotonic()
    monkeypatch.setattr(StrongAvoider, 'refresh', refresh)
    monkeypatch.setattr(openpoker_strong, 'REQUEUE_DELAY', .05)
    monkeypatch.setattr(client, 'active_game', lambda _: dict(playing=True, table_id='T', seat=3))

    def table(n):
        return dict(type='table_state', table_id='T', hand_id='h1', table_seq=10, hero={'seat': 3},
                    seats=[dict(seat=s, name=nm, status='active', stack=5000)
                           for s, nm in ((0, 'a'), (1, 'b'), (3, 'hero'))[3 - n:]])

    for flag in (False, True):
        sent = []

        async def messages():
            yield json.dumps(dict(type='connected', name='hero'))
            yield json.dumps(table(3))
            yield json.dumps(dict(type='player_left', table_id='T', seat=0, name='a'))
            yield json.dumps(dict(type='season_ended'))

        class Socket:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def send(self, message): sent.append(json.loads(message))
            def __aiter__(self): return messages()
        monkeypatch.setattr(websockets, 'connect', lambda *a, **k: Socket())
        args = SimpleNamespace(stop_on_season_end=True, auto_rebuy=False, buy_in=5000,
                               log=tmp_path / f'{flag}.jsonl', avoid_strong='leave', strong_bb100=None,
                               heads_up_guard=flag)
        asyncio.run(client.run(args, object(), 'test-key'))
        assert any(m['type'] == 'leave_table' for m in sent) == flag

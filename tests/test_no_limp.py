"""Tests for --no-limp (poker/no_limp.py): first-in detection, the override, RNG pairing, client wiring."""
import json
from pathlib import Path
from random import Random

import pytest

from poker import history_cfr
from poker.fast_game import FastGame
from poker.no_limp import DEFAULT_FLOORS, NoLimp, first_in
from poker.rule_opponents import chen

CACHE = Path(__file__).resolve().parents[1] / 'runs' / 'cache' / 'preflop-cache.json'
needs_cache = pytest.mark.skipif(not CACHE.exists(), reason='build runs/cache/preflop-cache.json first')

STRONG = ('Qh', 'Qd')      # Chen 14
WEAK = ('Kh', '7d')        # Chen 3


def _game_to_hero(actions, hole=None, seed=11):
    """Lean 6-max game (button 5) after ``actions``; returns (game, observation)."""
    game = FastGame(seed, button=5, stacks=[500] * 6, lean=63)
    for a in actions:
        o = game.observe()
        game.history.append((o.player, o.position, o.street, a, o.pot, o.call))
        game.act(a, checked=False)
    o = game.observe()
    if hole is not None:
        from dataclasses import replace
        o = replace(o, hole=hole)
    return game, o


def _policy(o, row, visits=100):
    """A real HistoryPolicy whose only learned row is ``row`` at ``o``."""
    key = history_cfr.observation_key(o)
    saved = dict(sums={key: row}, visits={key: visits}, stack_bb=100, abstraction=history_cfr.VERSION)
    policy = history_cfr.HistoryPolicy(saved, seed=0, min_visits=64, learned_postflop=False)
    return policy


def test_first_in_detection():
    _, utg = _game_to_hero([])
    assert utg.position == 2 and first_in(utg)
    _, co = _game_to_hero(['fold', 'fold'])
    assert co.position == 4 and first_in(co)
    _, sb = _game_to_hero(['fold'] * 4)
    assert sb.position == 0 and sb.call == 1 and first_in(sb)
    _, after_limp = _game_to_hero(['call'])
    assert not first_in(after_limp)
    _, after_raise = _game_to_hero([5])
    assert not first_in(after_raise)
    _, bb = _game_to_hero(['fold'] * 4 + ['call'])
    assert bb.position == 1 and not first_in(bb)
    _, flop = _game_to_hero(['call'] + ['fold'] * 3 + ['call', 'call'])
    assert flop.street == 1 and not first_in(flop)


def test_learned_limp_becomes_open_for_strong_and_fold_for_weak():
    _, o = _game_to_hero([], hole=STRONG)
    assert o.legal == ('call', 'fold', 4, 5)
    # Learned row: (almost) always limp; its raise mass prefers the 2 BB open.
    policy = NoLimp(_policy(o, [1.0, 0.0, 1e-12, 0.0]), floors={2: 7})
    assert policy.act(o, history_complete=True) == 4
    assert policy.overrides == policy.raised == 1 and policy.last['original'] == 'call'
    _, weak = _game_to_hero([], hole=WEAK)
    policy = NoLimp(_policy(weak, [1.0, 0.0, 0.0, 0.0]), floors={2: 7})
    assert policy.act(weak, history_complete=True) == 'fold'
    assert policy.folded == 1 and policy.last['chen'] == chen(WEAK)


def test_pair_floor_keeps_the_limp_between_fold_and_raise_scores():
    for hole, expected in ((STRONG, 5), (WEAK, 'fold'), (('Ah', '7d'), 'call')):   # Chen 14, 3, 5
        _, o = _game_to_hero([], hole=hole)
        assert NoLimp(_policy(o, [1.0, 0.0, 0.0, 0.0]), floors={2: (4, 9)}).act(o, history_complete=True) == expected


def test_default_raises_every_learned_first_in_limp():
    for hole in (STRONG, WEAK, ('2c', '7d')):
        _, o = _game_to_hero(['fold', 'fold', 'fold'], hole=hole)    # button
        assert NoLimp(_policy(o, [1.0, 0.0, 0.0, 0.0])).act(o, history_complete=True) == 5


def test_open_size_defaults_to_two_and_a_half_bb_without_raise_mass():
    _, o = _game_to_hero([], hole=STRONG)
    policy = NoLimp(_policy(o, [1.0, 0.0, 0.0, 0.0]), floors={2: 7})
    assert policy.act(o, history_complete=True) == 5


def test_unchanged_outside_learned_first_in_limps():
    _, o = _game_to_hero([], hole=STRONG)
    # Learned raise and learned fold pass through.
    assert NoLimp(_policy(o, [0.0, 0.0, 0.0, 1.0]), floors={2: 7}).act(o, history_complete=True) == 5
    _, weak = _game_to_hero([], hole=WEAK)
    assert NoLimp(_policy(weak, [0.0, 1.0, 0.0, 0.0]), floors={2: -2}).act(weak, history_complete=True) == 'fold'
    # Position without a floor keeps its limp (e.g. the small blind left alone).
    _, sb = _game_to_hero(['fold'] * 4, hole=WEAK)
    wrapped = NoLimp(_policy(sb, [1.0, 0.0, 0.0, 0.0]), floors={2: 7})
    assert wrapped.act(sb, history_complete=True) == 'call' and wrapped.overrides == 0
    assert wrapped.limps_seen == 1
    # Over-limps are not first-in.
    _, over = _game_to_hero(['call'], hole=WEAK)
    wrapped = NoLimp(_policy(over, [1.0] + [0.0] * (len(over.legal) - 1)), floors={p: 99 for p in range(6)})
    assert wrapped.act(over, history_complete=True) == 'call' and wrapped.limps_seen == 0
    # Unverified history: the learned row is not used, so the fallback's action stands.
    _, o2 = _game_to_hero([], hole=WEAK)
    inner = _policy(o2, [1.0, 0.0, 0.0, 0.0])
    inner.fallback.act = lambda obs: 'call'
    wrapped = NoLimp(inner, floors={2: 99})
    assert wrapped.act(o2, history_complete=False) == 'call' and wrapped.overrides == 0


def test_override_consumes_the_policy_rng_like_v9():
    _, o = _game_to_hero([], hole=STRONG)
    row = [0.5, 0.2, 0.1, 0.2]
    plain, wrapped = _policy(o, row), NoLimp(_policy(o, row), floors={2: 7})
    for seed in range(50):
        plain.rng.seed(seed)
        wrapped.rng.seed(seed)
        a, b = plain.act(o, history_complete=True), wrapped.act(o, history_complete=True)
        assert b == a or (a == 'call' and b in (4, 5))
        assert plain.rng.random() == wrapped.rng.random()


def test_row_mode_drops_the_call_from_the_learned_mix():
    hits = []
    for hole in (STRONG, WEAK, ('Ah', 'Kd'), ('9h', '8h'), ('2c', '7d')):
        _, o = _game_to_hero([], hole=hole)
        hits.append(NoLimp(_policy(o, [0.5, 0.5, 0.0, 0.0]), floors={2: 'row'}).act(o, history_complete=True))
        assert NoLimp(_policy(o, [0.5, 0.0, 0.0, 0.5]), floors={2: 'row'}).act(o, history_complete=True) == 5
    assert set(hits) == {'fold'}


def test_attributes_reach_the_learned_policy():
    _, o = _game_to_hero([])
    inner = _policy(o, [1.0, 0.0, 0.0, 0.0])
    wrapped = NoLimp(inner)
    sentinel = object()
    wrapped.fallback = sentinel
    assert inner.fallback is sentinel and wrapped.sums is inner.sums and wrapped.floors == DEFAULT_FLOORS


def _snapshot(game, o):
    top = max(game.bets)
    hi = game.stacks[o.position] + game.bets[o.position]
    lo = min(hi, top + max(2, game.raise_size))
    return dict(table_id='t', hand_id='h', dealer_seat=5, big_blind=20, pot=o.pot * 10, board=[],
                actor_seat=o.player,
                seats=[dict(seat=game.order[i], in_hand=True, folded=not game.active[i],
                            stack=game.stacks[i] * 10, bet=game.bets[i] * 10) for i in range(6)],
                hero=dict(seat=o.player, hole_cards=list(o.hole), turn_token='x',
                          valid_actions=[dict(action='fold'), dict(action='call', amount=o.call * 10),
                                         dict(action='raise', min=lo * 10, max=hi * 10)]))


def test_client_decision_attributes_no_limp():
    from poker.equity_pricing import VERSION_V5, make_fallback
    from poker.fish_preflop import FishPreflop
    from scripts.openpoker_client import decision
    game, o = _game_to_hero([], hole=STRONG)
    inner = _policy(o, [1.0, 0.0, 0.0, 0.0])
    inner.fallback = make_fallback(VERSION_V5, solve_river=False)
    policy = FishPreflop(NoLimp(inner), steal=False)
    result = decision(_snapshot(game, o), policy, tuple(game.history), history_complete=True)
    assert result['action'] == 'raise' and result['amount'] == 50
    assert decision.last['decision_source'] == 'no_limp' and decision.last['no_limp']['original'] == 'call'
    # Without the wrapper the same row limps, attributed to the learned policy.
    inner2 = _policy(o, [1.0, 0.0, 0.0, 0.0])
    inner2.fallback = make_fallback(VERSION_V5, solve_river=False)
    result = decision(_snapshot(game, o), FishPreflop(inner2, steal=False), tuple(game.history),
                      history_complete=True)
    assert result['action'] == 'call' and decision.last['decision_source'] == 'learned_policy'
    assert 'no_limp' not in decision.last


def test_client_flag_wraps_learned_policy_only_when_set(tmp_path, monkeypatch):
    import sys
    from scripts import openpoker_client
    from scripts.openpoker_client import core_policy, policy_layer
    from tests.test_v6_anti_exploit import V5_FAST_FLAGS, _client_checkpoint
    monkeypatch.chdir(tmp_path)
    seen = {}

    async def fake_run(args, policy, key):
        seen['policy'] = policy

    monkeypatch.setattr(openpoker_client, 'run', fake_run)
    monkeypatch.setenv('OPEN_POKER_API_KEY', 'test-placeholder')
    base = ['client', '--checkpoint', str(_client_checkpoint(tmp_path)), *V5_FAST_FLAGS]
    fish = ['--fish-exploit', '--avoid-strong', 'leave']
    monkeypatch.setattr(sys, 'argv', base + fish)
    openpoker_client.main()
    assert policy_layer(seen['policy'], NoLimp) is None
    monkeypatch.setattr(sys, 'argv', base + fish + ['--no-limp'])
    openpoker_client.main()
    layer = policy_layer(seen['policy'], NoLimp)
    assert layer is not None and layer.floors == DEFAULT_FLOORS
    assert isinstance(core_policy(seen['policy']), history_cfr.HistoryPolicy)
    assert seen['policy'].fallback is core_policy(seen['policy']).fallback


@needs_cache
def test_detect_only_wrapper_is_identical_to_v9_in_simulation():
    from scripts import no_limp_benchmark as B
    from poker.large_open import LargeOpenTable
    from poker.opponent_ranges import RangeProfileBook
    root = Path(__file__).resolve().parents[1]
    saved = json.loads(CACHE.read_text())['policy']
    table = LargeOpenTable.load(root / 'artifacts/large-open/table-train-001.json')
    book = RangeProfileBook.load(root / 'artifacts/opponent-ranges/book-sim.json')
    measured = dict(fish=(.0546, .4374), reg=(.3906, .3527))
    pure, detect = B.build_v9(saved, table, book), B.build_v9(saved, table, book, floors={})
    nolimp = B.build_v9(saved, table, book, floors=B.ARMS['mid'])
    regs = [B.build_v9(saved, table, book) for _ in range(3)]
    fish = B.StickyFish(seed=7)
    changed = 0
    for seed in range(200):
        h, tags, st = B.lineup('fish3_reg2', 4242 + seed)
        a = B.play(pure, regs, fish, seed, h, tags, st, measured)
        b = B.play(detect, regs, fish, seed, h, tags, st, measured)
        c = B.play(nolimp, regs, fish, seed, h, tags, st, measured)
        assert a == b and a[2] == c[2] == 0
        changed += c[1] != a[1]
    assert B.no_limp_layer(detect[0]).overrides == 0
    assert changed == B.no_limp_layer(nolimp[0]).overrides > 0

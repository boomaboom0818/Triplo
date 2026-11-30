"""Large-open defense: spot parsing, legal mapping, gate, trainer pieces, cache, identity."""
from collections import Counter
import json
from pathlib import Path

import pytest

from poker.fast_eval import NAMES
from poker.fast_game import BIG_BLIND, FastGame
from poker.large_open import (ACTIONS, SCHEMA, LargeOpenDefense, LargeOpenTable, Spot, hand_bucket,
                              parse_spot, raise_target, to_legal)
from poker.large_open_opponents import TEST_FAMILIES, TRAIN_FAMILIES, LargeOpener, StickyFish

CACHE = Path(__file__).resolve().parents[1] / 'runs' / 'cache' / 'preflop-cache.json'
needs_cache = pytest.mark.skipif(not CACHE.exists(), reason='build runs/cache/preflop-cache.json first')


def _game_to_hero(actions, stacks=None, hero=None):
    """Lean 6-max game (button 5); apply ``actions`` in order; return (game, observation)."""
    game = FastGame(11, button=5, stacks=stacks or [500] * 6, lean=63)
    for a in actions:
        o = game.observe()
        game.history.append((o.player, o.position, o.street, a, o.pot, o.call))
        game.act(a, checked=False)
    o = game.observe()
    if hero is not None:
        assert o.position == hero
    return game, o


def test_parse_spot_contexts():
    # UTG (2) opens 3.5 BB, HJ folds, CO (4) to act.
    _, o = _game_to_hero([7, 'fold'], hero=4)
    s = parse_spot(o, lambda i: False)
    assert s == Spot('3.5', 'ip', 'reg', 0, 2, 7)
    # Fish opener with only fish behind -> fish_iso; a regular still live -> fish.
    assert parse_spot(o, lambda i: True).opener == 'fish_iso'
    assert parse_spot(o, lambda i: i == 2).opener == 'fish'
    # 4 BB open, cold caller, BB to act.
    _, o = _game_to_hero([8, 'call', 'fold', 'fold', 'fold'], hero=1)
    s = parse_spot(o, lambda i: False)
    assert (s.size, s.seat, s.mw, s.opener_pos) == ('4', 'bb', 1, 2)
    assert parse_spot(o, lambda i: False).key(False) == '4|bb|reg'


@pytest.mark.parametrize('actions', [
    [5, 'fold'],                 # 2.5 BB open: trained size, not ours
    [10, 'fold'],                # 5 BB open: out of scope
    ['call', 7, 'fold', 'fold'], # limp before the open
    [6, 14],                     # facing a 3-bet
])
def test_parse_spot_rejects(actions):
    _, o = _game_to_hero(actions)
    assert parse_spot(o, lambda i: False) is None


def test_parse_spot_rejects_short_and_second_decision():
    _, o = _game_to_hero([7, 'fold'], stacks=[500, 500, 44, 500, 500, 500])
    assert parse_spot(o, lambda i: False) is None       # opener 22 BB deep: < 20 BB behind after the open
    _, o = _game_to_hero([6, 'fold', 'fold', 'fold', 15, 'fold'])
    assert o.position == 2 and parse_spot(o, lambda i: False) is None


def test_actions_are_legal_and_sized():
    for acts, seat in (([7, 'fold'], 'ip'), ([6, 'fold', 'fold', 'fold'], 'sb'), ([8, 'fold', 'fold', 'fold', 'fold'], 'bb')):
        _, o = _game_to_hero(acts)
        s = parse_spot(o, lambda i: False)
        assert s.seat == seat
        for c in ACTIONS:
            assert to_legal(o, s, c) in o.legal
        r = raise_target(o, s)
        assert isinstance(r, int) and r > s.open_to * 2 and r < o.stacks[o.position]


@pytest.mark.parametrize('actions,hero', [([7, 'fold'], 4), ([7, 'fold', 'fold', 'fold'], 0),
                                         ([7, 'fold', 'fold', 'fold', 'fold'], 1)])
def test_depth_gate_counts_posted_blinds_not_amount_owed(actions, hero):
    stacks = [500] * 6
    stacks[hero] = 46  # 39 chips behind after calling the 7-chip open.
    _, short = _game_to_hero(actions, stacks=stacks, hero=hero)
    assert parse_spot(short, lambda i: False) is None
    stacks[hero] = 47  # Exactly the 40-chip behind threshold after calling.
    _, boundary = _game_to_hero(actions, stacks=stacks, hero=hero)
    assert parse_spot(boundary, lambda i: False) is not None


def test_hand_bucket():
    assert hand_bucket(('As', 'Ah')) == 'p0'
    assert hand_bucket(('Ks', 'Qs'))[0] == 's'
    assert hand_bucket(('7d', '2c')) == 'o11'


def _cell(n, means, base_mean, sd=1.0):
    k = len(ACTIONS)
    s = [m * n for m in means]
    d = [(m - base_mean) * n for m in means]
    dsq = [((m - base_mean) ** 2 + sd ** 2) * n for m in means]
    return dict(n=n, sum=s, dsum=d, dsq=dsq, regret=[0.] * k, avg=[0.] * k, base={})


def test_gate():
    clear = _cell(100, [-1.0, 2.0, 0.5], 0.0, sd=3.0)          # call +2 BB, SE 0.3
    noisy = _cell(100, [-1.0, 0.2, 0.0], 0.0, sd=10.0)         # call +0.2, SE 1.0
    assert LargeOpenTable.choose(clear, 'gated') == 'call'
    assert LargeOpenTable.choose(noisy, 'gated') is None
    assert LargeOpenTable.choose(noisy, 'best') == 'call'
    assert LargeOpenTable.choose(_cell(5, [0, 9, 0], 0), 'gated', min_n=30) is None


def _table(choice):
    means = [1.0 if a == choice else -1.0 for a in ACTIONS]
    cell = _cell(200, means, -1.0, sd=1.0)
    cells = {f'{s}|{seat}|{o}': {f'{k}{b}': cell for k in 'pso' for b in range(12)}
             for s in ('3', '3.5', '4') for seat in ('ip', 'sb', 'bb') for o in ('reg', 'fish', 'fish_iso')}
    return LargeOpenTable(dict(schema=SCHEMA, cells=cells))


class _Inner:
    """Stand-in policy: records calls, always calls."""
    def __init__(self):
        self.calls = 0
        self.fallback = type('F', (), {'is_fish': staticmethod(lambda i: False)})()

    def act(self, o, **kw):
        self.calls += 1
        return 'call'


def test_adapter_overrides_only_in_spot_and_defers_otherwise():
    inner = _Inner()
    pol = LargeOpenDefense(inner, _table('raise'))
    _, o = _game_to_hero([7, 'fold'])
    a = pol.act(o)
    assert isinstance(a, int) and a in o.legal and pol.overrides == 1 and inner.calls == 0
    _, o2 = _game_to_hero([5, 'fold'])                  # 2.5 BB open: defer
    assert pol.act(o2) == 'call' and inner.calls == 1
    off = LargeOpenDefense(_Inner(), _table('raise'), enabled=False)
    assert off.act(o) == 'call' and off.overrides == 0
    assert LargeOpenDefense(_Inner(), None).act(o) == 'call'          # no table = off
    ctx = LargeOpenDefense(_Inner(), _table('fold'), contexts=['4|ip|reg'])
    assert ctx.act(o) == 'call' and ctx.overrides == 0                  # 3.5 not allowed
    # attribute forwarding (stack_press swaps fallback through the wrapper)
    pol.fallback = 'x'
    assert inner.fallback == 'x'


def test_opener_class_hook():
    t = _table('fold')
    t.cells['3.5|ip|reg_wide'] = {f'{k}{b}': _cell(200, [-1, 1, -1], -1) for k in 'pso' for b in range(12)}
    pol = LargeOpenDefense(_Inner(), t, opener_class=lambda o, pos: 'reg_wide')
    _, o = _game_to_hero([7, 'fold'])
    assert pol.act(o) == 'call'
    pol2 = LargeOpenDefense(_Inner(), t, opener_class=lambda o, pos: 'unknown_class')
    assert pol2.act(o) == 'fold'                                        # falls back to default class


def test_families_disjoint_and_openers_size_as_specified():
    assert not set(TRAIN_FAMILIES) & set(TEST_FAMILIES)
    sizes = Counter()
    for fam in ('fixed35', 'svan', 'three', 'tight4', 'wide4'):
        op = LargeOpener(inner=None, family=fam, salt='t')
        for seed in range(200):
            game = FastGame(seed, button=5, stacks=[500] * 6, lean=63)
            o = game.observe()                                          # UTG first in
            a = op.act(o, game)
            if isinstance(a, int):
                sizes[fam, a] += 1
    assert set(k[1] for k in sizes if k[0] == 'fixed35') == {7}
    assert set(k[1] for k in sizes if k[0] == 'three') == {6}
    assert set(k[1] for k in sizes if k[0] == 'svan') == {5, 8}
    assert sizes['wide4', 8] > sizes['tight4', 8]


def test_svan_tell_big_opens_are_stronger():
    from poker.fish_preflop import hand_rank
    op = LargeOpener(inner=None, family='svan', salt='t')
    big, small = [], []
    for seed in range(600):
        game = FastGame(seed, button=5, stacks=[500] * 6, lean=63)
        o = game.observe()
        a = op.act(o, game)
        if isinstance(a, int):
            (big if a == 8 else small).append(hand_rank(o.hole))
    assert sum(big) / len(big) < sum(small) / len(small) - .1


def test_sticky_fish_calls_three_bets():
    fish = StickyFish(seed=1)
    calls = total = 0
    for seed in range(300):
        game = FastGame(seed, button=5, stacks=[500] * 6, lean=0)
        o = game.observe()
        a = fish.act(o, game)
        if not isinstance(a, int):
            continue
        game.history.append((o.player, o.position, o.street, a, o.pot, o.call)); game.act(a, checked=False)
        o = game.observe()
        game.history.append((o.player, o.position, o.street, 3 * a, o.pot, o.call)); game.act(3 * a, checked=False)
        while game.observe().position != 2:
            o = game.observe(); game.history.append((o.player, o.position, 0, 'fold', o.pot, o.call)); game.act('fold', checked=False)
        r = fish.act(game.observe(), game)
        total += 1
        calls += r == 'call'
    assert total > 20 and calls / total > .8


def test_trainer_update_and_swap_hole():
    from scripts.train_large_open import new_cell, swap_hole, update
    c = new_cell()
    for _ in range(50):
        update(c, [-1.0, 3.0, 0.0], -1.0, 'fold')
    assert c['n'] == 50 and c['dsum'][1] == pytest.approx(200.0) and c['base']['fold'] == 50
    assert c['regret'][1] > 0 and c['regret'][0] == 0
    assert max(range(3), key=lambda i: c['avg'][i]) == 1
    game, _ = _game_to_hero([7, 'fold'])
    hero = game.actors[0]
    unseen = game.deck[20:22]
    g = swap_hole(game, hero, tuple(unseen))
    assert g.hole[hero] == tuple(unseen)
    for i in range(6):
        if i != hero:
            assert g.hole[i] == game.hole[i]
    assert g.deck[12:20] == game.deck[12:20]                            # burns and board untouched
    assert sorted(g.deck) == list(range(52)) and game.hole[hero] != g.hole[hero]
    with pytest.raises(ValueError):
        swap_hole(game, hero, (game.deck[14], game.deck[21]))           # a board card


def test_stream_preflop_cache(tmp_path, monkeypatch):
    import scripts.build_preflop_cache as B
    doc = {'schema': 1, 'abstraction': 'history-compact-v1', 'stack_bb': 100, 'regrets': {},
           'sums': {f'{st}0{i}|x|{i}': [float(i), 1.5e3, 2] for st in range(3) for i in range(40)},
           'visits': {f'{st}0{i}|x|{i}': i for st in range(3) for i in range(40)},
           'decision_guard': 'equity-pressure-v1'}
    src = tmp_path / 'ck.json'
    src.write_text(json.dumps(doc))
    monkeypatch.setattr(B, 'CHUNK', 37)                                 # force many chunk boundaries
    out = tmp_path / 'cache.json'
    built = B.build(src, out)
    pol, _ = B.load_cache(out)
    assert pol['sums'] == {k: v for k, v in doc['sums'].items() if k[0] == '0'}
    assert pol['visits'] == {k: v for k, v in doc['visits'].items() if k[0] == '0'}
    assert pol['decision_guard'] == 'equity-pressure-v1' and pol['stack_bb'] == 100
    assert built['rows'] == 40
    with pytest.raises(ValueError):
        B.load_cache(out, learned_postflop=True)


@pytest.fixture(scope='module')
def sim():
    from scripts import large_open_sim as S
    saved, _ = S.load_saved(CACHE)
    return S, saved, S.measured_profiles(saved)


@needs_cache
def test_sim_reproduces_fish_field_benchmark_v8(sim):
    import scripts.fish_field_benchmark as F
    from poker.fish_preflop import FishPreflop
    from poker.nocode_model import NoCodeFish
    S, saved, prof = sim
    cfg = F.arm_config('v8_fast')
    ref = FishPreflop(F.build_policy(saved, cfg), **cfg['preflop'])
    regs = [F.build_policy(saved, F.ARM_PRESETS['v7_fast']) for _ in range(3)]
    hero = S.build_v8(saved)
    pool = S.Seats(saved, NoCodeFish(seed=7))
    for field in F.FIELDS:
        for seed in range(7000, 7030):
            h, others, stacks = F.deal(field, seed)
            a = F.play(ref, F.REG_BB, regs, NoCodeFish(seed=7), seed, h, others, stacks, prof)
            hh, tags, st = S.lineup(field, seed)
            assert S.play(hero, pool, seed, hh, tags, st, prof)['net'] == a


@needs_cache
def test_adapter_off_is_identical_to_v8(sim):
    S, saved, prof = sim
    v8 = S.build_v8(saved)
    off = LargeOpenDefense(S.build_v8(saved), _table('raise'), enabled=False)
    on = LargeOpenDefense(S.build_v8(saved), _table('raise'))
    pool = S.Seats(saved, StickyFish(seed=7))
    changed = overrides = 0
    for seed in range(400):
        hh, tags, st = S.lineup('fish3_reg2', seed, .6, TEST_FAMILIES)
        a = S.play(v8, pool, seed, hh, tags, st, prof)
        b = S.play(off, pool, seed, hh, tags, st, prof)
        c = S.play(on, pool, seed, hh, tags, st, prof)
        assert (a['digest'], a['net']) == (b['digest'], b['net'])
        overrides += c['override']
        if not c['override']:
            assert c['digest'] == a['digest']                           # untouched hands identical
        changed += c['digest'] != a['digest']
    assert overrides > 0 and changed > 0


@needs_cache
def test_client_attributes_nested_large_open_action_to_correct_layer(sim):
    from poker.postflop_guards import PostflopGuardPolicy
    from poker.fish_preflop import FishPreflop
    from scripts.openpoker_client import decision, policy_layer, core_policy
    S, saved, _ = sim
    game, o = _game_to_hero([6, 'fold'], hero=4)
    fish = S.build_v8(saved)
    policy = LargeOpenDefense(PostflopGuardPolicy(fish), _table('call'), only_unlearned=False)
    assert policy_layer(policy, FishPreflop) is fish
    assert core_policy(policy) is fish.inner
    top = max(game.bets)
    hi = game.stacks[o.position] + game.bets[o.position]
    lo = min(hi, top + max(2, game.raise_size))
    snapshot = dict(table_id='test-table', hand_id='test-hand', dealer_seat=5,
                    big_blind=20, pot=o.pot * 10, board=[], actor_seat=o.player,
                    seats=[dict(seat=game.order[i], in_hand=True, folded=not game.active[i],
                                stack=game.stacks[i] * 10, bet=game.bets[i] * 10)
                           for i in range(6)],
                    hero=dict(seat=o.player, hole_cards=list(o.hole), turn_token='test',
                              valid_actions=[dict(action='fold'), dict(action='call', amount=o.call * 10),
                                             dict(action='raise', min=lo * 10, max=hi * 10)]))
    result = decision(snapshot, policy, tuple(game.history), history_complete=True)
    assert result['action'] == 'call'
    assert decision.last['decision_source'] == 'large_open_policy'
    assert policy.overrides == 1 and fish.overrides == 0

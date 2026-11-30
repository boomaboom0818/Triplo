import json
from random import Random

import pytest

from poker.equity_policy import calibrated_range, estimate_equity, opponent_ranges
from poker.equity_pricing import VERSION_V5, make_fallback
from poker.fast_eval import CARD_ID
from poker.fast_game import FastGame
from poker.opponent_range_logs import read_session
from poker.opponent_ranges import (SCHEMA, OpponentRangeProfile, ProfileRangeModel, PublicHand, RangeObservations,
                                   RangeProfileBook, Shrinkage, _empty, adjusted_factors, attach, fit_book,
                                   fit_profile, hand_percentile, population, preflop_category, preflop_roles,
                                   street_outcomes)
from poker.range_calibration import FACTORS


def test_client_binds_padded_active_positions_without_calling_stats():
    from scripts.openpoker_client import opponent_profiles
    fallback = make_fallback(VERSION_V5)
    model = ProfileRangeModel(lambda name: None)
    attach(fallback, model)
    seats = [dict(name='hero', folded=False), dict(name='small', folded=False),
             dict(name='gone', folded=True), dict(name='button', folded=False)]
    assert opponent_profiles(fallback, seats, pad=2, position=0) is None
    assert model.positions == {1: 'small', 5: 'button'}
    # A new lineup must clear old names, including with no eligible opponents.
    opponent_profiles(fallback, [dict(name='hero', folded=False)], pad=0, position=0)
    assert model.positions == {}


def random_states(seed, count, min_street=1):
    """Observations from random lean play; yields (game, observation) on postflop decisions."""
    rng = Random(seed)
    out = []
    g = 0
    while len(out) < count:
        game = FastGame(seed * 1000 + g, button=5, stacks=[rng.choice((60, 120, 200, 500)) for _ in range(6)],
                        lean=True)
        g += 1
        while game.live:
            o = game.observe()
            if o.street >= min_street:
                out.append((game.clone(), o))
            legal = list(o.legal)
            weights = [3 if a == 'call' else 1 if a == 'fold' else .6 for a in legal]
            game.act(rng.choices(legal, weights)[0])
    return out[:count]


def wide_profile(name='wide', hands=400):
    """A 65% opener who bets most flops, fitted from synthetic public counts."""
    p = _empty()
    p.update(hands=hands, unopened=300, opens=195, limps=3, faced=200, threebets=40, flats=40)
    p['sizes']['mid'] = 195
    p['lines']['1'].update({'bet/raise|0': 150, 'check|0': 30, 'call|1': 10, 'fold': 10})
    pop = population({'x': _baseline_counts()})
    return fit_profile(name, p, pop)


def _baseline_counts():
    p = _empty()
    p.update(hands=1000, unopened=800, opens=200, limps=30, faced=600, threebets=30, flats=150)
    for s in ('1', '2', '3'):
        p['lines'][s].update({'bet/raise|0': 200, 'bet/raise|1': 60, 'call|1': 150, 'check|0': 450, 'fold': 140})
    return p


# -- identity ------------------------------------------------------------------

def test_unbound_or_neutral_model_reproduces_v3_ranges():
    empty = fit_profile('nobody', _empty(), population({'x': _baseline_counts()}))
    assert empty.neutral
    model = ProfileRangeModel({'n': empty}.get)
    model.bind({i: 'n' for i in range(6)})
    for _, o in random_states(1, 40):
        hole = tuple(CARD_ID[c] for c in o.hole)
        board = tuple(CARD_ID[c] for c in o.board)
        known = tuple(sorted(hole + board))
        opponents = [i for i, a in enumerate(o.active) if a and i != o.position]
        assert model.ranges(o, known, board, opponents) == opponent_ranges(o, known, board, opponents, 'v3')
        assert estimate_equity(o, 64, model) == estimate_equity(o, 64, 'v3')
    assert model.used == 0


def test_zero_alpha_profile_prior_is_v3_prior():
    prof = wide_profile()
    flat = OpponentRangeProfile(prof.name, prof.n_hands, prof.widths, prof.bucket_widths, prof.fuzz,
                                tuple((c, 0.0) for c, _ in prof.alphas),
                                tuple((s, l, p0, p0) for s, l, _, p0 in prof.line_rates))
    assert flat.neutral


def test_adjusted_factors_identity_and_direction():
    f = FACTORS['flop|bet/raise|0']
    assert adjusted_factors(f, 1, .2, .2) is f
    looser = adjusted_factors(f, 1, .45, .2)
    tighter = adjusted_factors(f, 1, .10, .2)
    # A frequent bettor's bets are less concentrated on strong classes.
    assert looser[0] / looser[3] < f[0] / f[3] < tighter[0] / tighter[3]


def test_policy_actions_identical_without_or_with_neutral_model():
    kwargs = dict(stack_press=True, deep_value=True, solve_river=True, defend_3bet=True, flop_peel=True,
                  turn_defend=True, fish_size={1: .75, 2: 1.0, 3: 1.25}, fish_raise=('top', .6))
    base = make_fallback(VERSION_V5, **kwargs)
    cand = make_fallback(VERSION_V5, **kwargs)
    model = ProfileRangeModel(RangeProfileBook({}, {}).profile_for)
    attach(cand, model)
    assert cand.RANGE_MODEL is model and type(cand).RANGE_MODEL == 'v3'
    for _, o in random_states(2, 60):
        model.bind({i: 'anyone' for i in range(6)})
        assert base.act(o) == cand.act(o)
    attach(cand, None)
    assert cand.RANGE_MODEL == 'v3'


# -- behaviour -------------------------------------------------------------------

def test_wide_opener_range_is_weaker_and_actions_stay_legal():
    prof = wide_profile()
    assert prof.width('open') > .5
    model = ProfileRangeModel({'wide': prof}.get)
    fb = attach(make_fallback(VERSION_V5, stack_press=True, deep_value=True, solve_river=True), model)
    lower = higher = 0
    for _, o in random_states(3, 80):
        model.bind({i: 'wide' for i in range(6) if i != o.position})
        a = fb.act(o)
        assert a in o.legal
        raisers = [h[1] for h in o.history if h[2] == 0 and isinstance(h[3], int) and o.active[h[1]]
                   and h[1] != o.position]
        if raisers:
            eq_v3, _ = estimate_equity(o, 128, 'v3')
            eq_p, _ = estimate_equity(o, 128, model)
            lower += eq_p < eq_v3 - .01
            higher += eq_p > eq_v3 + .01
    assert higher > lower


def test_sparse_evidence_shrinks_to_population():
    pop = population({'x': _baseline_counts()})
    few = _empty()
    few.update(hands=3, unopened=3, opens=3)
    prof = fit_profile('few', few, pop, Shrinkage())
    assert abs(prof.width('open') - pop['open']) < .2
    assert prof.alpha('open') < .1
    many = _empty()
    many.update(hands=3000, unopened=3000, opens=1800)
    prof = fit_profile('many', many, pop, Shrinkage())
    assert abs(prof.width('open') - .6) < .01 and prof.alpha('open') > .98


def test_showdown_selection_does_not_set_width():
    # Only strong hands are ever shown: the width still comes from open frequency.
    pop = population({'x': _baseline_counts()})
    p = _empty()
    p.update(hands=500, unopened=400, opens=260)
    p['shown'] = [['open', 'small', .02, ['As', 'Ad']]] * 50
    prof = fit_profile('w', p, pop)
    assert prof.width('open') > .6 and prof.fuzz < Shrinkage().fuzz_prior


# -- public ingestion ---------------------------------------------------------------

def test_roles_and_outcomes():
    actions = [(2, 0, 'raise', 2.5), (3, 0, 'call', None), (4, 0, 'raise', 9.0), (5, 0, 'fold', None),
               (0, 0, 'call', None), (1, 0, 'check', None),
               (0, 1, 'check', None), (2, 1, 'raise', 5.0), (4, 1, 'raise', 15.0), (2, 1, 'fold', None),
               (0, 1, 'call', None)]
    roles = preflop_roles(actions)
    assert roles[2] == ('open', 2.5) and roles[4] == ('threebet', None)
    assert roles[3][0] == 'flat' and roles[1][0] == 'check'
    out = street_outcomes(actions, 1)
    assert out[2] == 'bet/raise|1' and out[4] == 'bet/raise|1' and out[0] == 'call|1'
    hist = [(0, p, s, int(a * 2) if k == 'raise' else 'fold' if k == 'fold' else 'call', 0, 1 if k == 'call' else 0)
            for p, s, k, a in actions[:6]]
    assert preflop_category(hist, 2) == ('open', 2.5) and preflop_category(hist, 3)[0] == 'flat'


def test_ingest_dedups_and_excludes_hero():
    hand = PublicHand('h1', {0: 'a', 1: 'b', 2: 'hero'}, [(2, 0, 'raise', 2.5), (0, 0, 'call', None),
                                                          (1, 0, 'fold', None)],
                      shown={0: ('Ah', 'Kd'), 2: ('2c', '2d')}, exclude=frozenset({2}))
    obs = RangeObservations()
    assert obs.ingest(hand) and not obs.ingest(hand)
    assert 'hero' not in obs.players
    assert obs.players['a']['hands'] == 1 and obs.players['a']['faced'] == 1
    assert [s[0] for s in obs.players['a']['shown']] == ['flat']


def _write_jsonl(path, records):
    path.write_text('\n'.join(json.dumps(r) for r in records) + '\n{"partial')


def test_live_parser_public_only(tmp_path):
    trace = [
        {'type': 'wire', 'message': {'type': 'hand_start', 'hand_id': 'H', 'blinds': {'big_blind': 20}}},
        {'type': 'wire', 'message': {'type': 'player_action', 'hand_id': 'H', 'seat': 0, 'name': 'ann',
                                     'action': 'raise', 'to_call_before': 20, 'contribution_delta': 60}},
        {'type': 'wire', 'message': {'type': 'player_action', 'hand_id': 'H', 'seat': 1, 'name': 'bob',
                                     'action': 'all_in', 'to_call_before': 60, 'contribution_delta': 40}},
        {'type': 'wire', 'message': {'type': 'player_action', 'hand_id': 'H', 'seat': 2, 'name': 'Triplo',
                                     'action': 'fold'}},
    ]
    result = {'hand_id': 'H', 'winners': [{'seat': 0, 'name': 'ann'}],
              'actions': [{'seat': 0, 'action': 'raise', 'amount': 60, 'street': 'preflop'},
                          {'seat': 1, 'action': 'all_in', 'amount': None, 'street': 'preflop'},
                          {'seat': 2, 'action': 'fold', 'amount': None, 'street': 'preflop'}],
              'shown_cards': {'0': ['Ah', 'Kh'], '1': ['7c', '2d'], '2': ['Qs', 'Qd']}}
    session = [{'type': 'hand_result', 'time': 1.0, 'seat': 2, 'result': result},
               {'type': 'hand_result', 'time': 2.0, 'seat': 2, 'result': result}]
    _write_jsonl(tmp_path / 't.jsonl', trace)
    _write_jsonl(tmp_path / 's.jsonl', session)
    hands, stats = read_session(tmp_path / 's.jsonl', tmp_path / 't.jsonl')
    assert stats['duplicates'] == 1 and len(hands) == 1
    h = hands[0]
    assert 2 in h.exclude and 2 not in h.shown
    assert h.actions[0] == (0, 0, 'raise', 3.0)
    assert h.actions[1][2] == 'call'           # all-in for less than the price is a call
    assert h.board is None                     # never seen by the hero
    obs = RangeObservations()
    obs.ingest(h)
    assert set(obs.players) == {'ann', 'bob'}


# -- persistence -----------------------------------------------------------------

def test_book_roundtrip_and_schema(tmp_path):
    obs = RangeObservations()
    obs.ingest(PublicHand('x', {0: 'a', 1: 'b'}, [(0, 0, 'raise', 3.0), (1, 0, 'call', None),
                                                  (1, 1, 'check', None), (0, 1, 'raise', 4.0), (1, 1, 'fold', None)],
                          shown={}))
    book = fit_book(obs, meta=dict(source='test'))
    book.save(tmp_path / 'b.json')
    again = RangeProfileBook.load(tmp_path / 'b.json')
    assert again.profiles == book.profiles and again.meta == {'source': 'test'}
    data = json.loads((tmp_path / 'b.json').read_text())
    assert data['schema'] == SCHEMA
    data['schema'] = 'other'
    with pytest.raises(ValueError):
        RangeProfileBook.from_json(data)


def test_profile_range_deterministic_and_percentiles():
    assert hand_percentile(('Ah', 'Ad')) < .01 and hand_percentile(('7c', '2d')) > .9
    prof = wide_profile()
    model = ProfileRangeModel({'wide': prof}.get)
    for _, o in random_states(4, 10):
        model.bind({i: 'wide' for i in range(6)})
        hole = tuple(CARD_ID[c] for c in o.hole)
        board = tuple(CARD_ID[c] for c in o.board)
        known = tuple(sorted(hole + board))
        opponents = [i for i, a in enumerate(o.active) if a and i != o.position]
        first = model.ranges(o, known, board, opponents)
        assert first == model.ranges(o, known, board, opponents)
        assert estimate_equity(o, 64, model) == estimate_equity(o, 64, model)
        for (pairs, cum, total), pos in zip(first, opponents):
            pre = any(h[1] == pos and h[2] == 0 and isinstance(h[3], int) for h in o.history)
            assert pairs == calibrated_range(known, board, pre, ())[0] or len(pairs) == len(cum)

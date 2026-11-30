"""Tests for poker.postflop_guards: default-off identity, legality, and each guard's narrow scope."""
from dataclasses import replace
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.game import Observation
from poker.history_cfr import COMPACT_VERSION, HistoryPolicy
from poker.nocode_model import NoCodeFish
from poker.postflop_guards import (
    PostflopGuardConfig,
    PostflopGuardPolicy,
    RECOMMENDED_GUARD_CONFIG,
    unwrap_policy,
)
from poker.river_solver_fallback import RiverSolverFallback
from poker import stack_press


class _StubFallback:
    """Minimal deterministic fallback stub for unit-testing PostflopGuardPolicy."""

    def __init__(self, action, last=None, fish_seats=()):
        self._action = action
        self.last = dict(last) if last is not None else {}
        self.fish_seats = set(fish_seats)
        self.profiles = {}

    def is_fish(self, pos):
        return pos in self.fish_seats

    def act(self, o):
        return self._action


class _StubPolicy:
    def __init__(self, fallback, *, increment_safeguard=False):
        self.fallback = fallback
        self.safeguards = 0
        self.covered = 0
        self.pressure_overrides = 0
        self._inc_sg = increment_safeguard

    def act(self, o, **kwargs):
        if self._inc_sg:
            self.safeguards += 1
        return self.fallback.act(o)


def _dummy_history_policy():
    saved = dict(
        schema=1, algorithm='history-live-mixture-es-v1', abstraction=COMPACT_VERSION,
        menu='lean-v3', players=6, stack_bb=100, sums={}, visits={},
    )
    pol = HistoryPolicy(saved, seed=0, min_visits=64, learned_postflop=False)
    pol.fallback = RiverSolverFallback(
        stack_press=True, deep_value=True, solve_river=True,
        defend_3bet=True, flop_peel=True, turn_defend=True,
        fish_size={1: 0.75, 2: 1.0, 3: 1.25}, fish_raise=('top', 0.6),
    )
    return FishPreflop(pol, steal=False)


def test_default_off_is_bit_for_bit_identical_on_live_deals():
    base = _dummy_history_policy()
    guarded = PostflopGuardPolicy(_dummy_history_policy())  # default PostflopGuardConfig() == all False
    assert not guarded.config.any_enabled()
    assert unwrap_policy(guarded) is guarded.inner.inner

    fish = NoCodeFish(seed=7)
    for seed in range(40):
        base.rng.seed(f'id-test:{seed}')
        guarded.rng.seed(f'id-test:{seed}')
        g1 = FastGame(seed, button=5, stacks=[250 * BIG_BLIND] * 6, lean=1)
        g2 = FastGame(seed, button=5, stacks=[250 * BIG_BLIND] * 6, lean=1)
        while g1.live and g2.live:
            o1, o2 = g1.observe(), g2.observe()
            assert o1 == o2
            if o1.position == 0:
                base.fallback.fish_seats = {1, 2, 3, 4, 5}
                guarded.fallback.fish_seats = {1, 2, 3, 4, 5}
                a1 = stack_press.act(base, o1, (), history_complete=True)
                a2 = stack_press.act(guarded, o2, (), history_complete=True)
                assert a1 == a2
                assert a2 in o2.legal
            else:
                a1 = fish.act(o1, g1)
                a2 = fish.act(o2, g2)
            g1.history.append((o1.player, o1.position, o1.street, a1, o1.pot, o1.call))
            g2.history.append((o2.player, o2.position, o2.street, a2, o2.pot, o2.call))
            g1.act(a1, checked=False)
            g2.act(a2, checked=False)
        assert g1.payoffs == g2.payoffs
    assert guarded.guard_overrides == 0


def test_river_board_plays_guard_stops_board_straight_bet_and_raise_call():
    # Exact pattern from live hand 6a2b80f0: KJ on 4-5-6-7-8 board straight (board_plays=True)
    obs_bet = Observation(
        player=2, position=2, hole=('Jc', 'Ks'), board=('4s', '6s', '5h', '7d', '8c'),
        stacks=(200, 200, 200, 200, 200, 200), active=(False, False, True, False, False, True),
        pot=23, call=0, street=3, legal=('call', 11, 23),
        history=((2, 2, 0, 5, 3, 2), (5, 5, 0, 'call', 8, 5)),
    )
    stub = _StubPolicy(_StubFallback(11, last={'river_solver': {'baseline': 'call', 'proposed': 11}}))
    pol = PostflopGuardPolicy(stub, river_board_plays_guard=True)
    assert pol.act(obs_bet) == 'call'
    assert pol.guard_counts['river_board_plays_check'] == 1

    # Facing a river raise while playing the board -> fold
    obs_raise = Observation(
        player=2, position=2, hole=('Jc', 'Ks'), board=('4s', '6s', '5h', '7d', '8c'),
        stacks=(200, 200, 189, 200, 200, 174), active=(False, False, True, False, False, True),
        pot=60, call=15, street=3, legal=('call', 'fold', 45),
        history=((2, 2, 3, 11, 23, 0), (5, 5, 3, 26, 34, 11)),
    )
    stub2 = _StubPolicy(_StubFallback('call', last={'equity': 0.44, 'pot_odds': 0.20}))
    pol2 = PostflopGuardPolicy(stub2, river_board_plays_guard=True)
    assert pol2.act(obs_raise) == 'fold'
    assert pol2.guard_counts['river_board_plays_fold_raise'] == 1

    # Nuts safeguard must NEVER be overridden
    stub_sg = _StubPolicy(_StubFallback('call'), increment_safeguard=True)
    pol_sg = PostflopGuardPolicy(stub_sg, river_board_plays_guard=True)
    assert pol_sg.act(obs_raise) == 'call'
    assert pol_sg.guard_overrides == 0


def test_river_solver_fish_nobluff_only_suppresses_fish_air_override():
    obs_air = Observation(
        player=2, position=2, hole=('As', 'Js'), board=('Qd', '9s', '2d', '5s', 'Kd'),
        stacks=(200, 200, 200, 200, 200, 200), active=(False, False, True, False, False, True),
        pot=68, call=0, street=3, legal=('call', 34, 68),
        history=((2, 2, 0, 5, 3, 2), (5, 5, 0, 'call', 8, 5)),
    )
    # Against fish: air check->bet override reverted to check
    fb_fish = _StubFallback(34, last={'river_solver': {'baseline': 'call', 'proposed': 34}}, fish_seats={5})
    pol_fish = PostflopGuardPolicy(_StubPolicy(fb_fish), river_solver_fish_nobluff='air')
    assert pol_fish.act(obs_air) == 'call'
    assert pol_fish.guard_counts['river_solver_fish_nobluff_air'] == 1

    # Against non-fish (reg): untouched
    fb_reg = _StubFallback(34, last={'river_solver': {'baseline': 'call', 'proposed': 34}}, fish_seats=set())
    pol_reg = PostflopGuardPolicy(_StubPolicy(fb_reg), river_solver_fish_nobluff='air')
    assert pol_reg.act(obs_air) == 34
    assert pol_reg.guard_overrides == 0

    # With a pair (not air) in 'air' mode: untouched
    obs_pair = replace(obs_air, hole=('Ks', 'Js'))
    fb_pair = _StubFallback(34, last={'river_solver': {'baseline': 'call', 'proposed': 34}}, fish_seats={5})
    pol_pair = PostflopGuardPolicy(_StubPolicy(fb_pair), river_solver_fish_nobluff='air')
    assert pol_pair.act(obs_pair) == 34
    assert pol_pair.guard_overrides == 0


def test_air_guards_preserve_unpaired_straights_and_flushes():
    for hole, board in [
        (('6c', '7d'), ('3s', '4h', '5c', 'Ks', 'Ad')),
        (('Ah', 'Qh'), ('2h', '5h', '9h', 'Kc', '3s')),
        # Improving a five-heart board still has the board's category.
        (('Ah', 'Qc'), ('2h', '5h', '9h', 'Kh', '3h')),
    ]:
        obs = Observation(player=2, position=2, hole=hole, board=board,
                          stacks=(200,) * 6, active=(False, False, True, False, False, True),
                          pot=68, call=0, street=3, legal=('call', 34, 68), history=())
        fb = _StubFallback(34, last={'river_solver': {'baseline': 'call', 'proposed': 34}}, fish_seats={5})
        guarded = PostflopGuardPolicy(_StubPolicy(fb), river_solver_fish_nobluff='air')
        assert guarded.act(obs) == 34
        facing = replace(obs, pot=100, call=32, legal=('call', 'fold'))
        call_fb = _StubFallback('call', last={'river_solver': {'baseline': 'fold', 'proposed': 'call'}})
        assert PostflopGuardPolicy(_StubPolicy(call_fb), river_solver_no_air_call=True).act(facing) == 'call'


def test_guard_diagnostics_survive_stack_press_and_nested_client_unwrap():
    from scripts.openpoker_client import core_policy
    obs = Observation(player=2, position=2, hole=('As', 'Js'),
                      board=('Qd', '9s', '2d', '5s', 'Kd'), stacks=(200,) * 6,
                      active=(False, False, True, False, False, True), pot=68, call=0,
                      street=3, legal=('call', 34, 68), history=())
    fb = _StubFallback(34, last={'river_solver': {'baseline': 'call', 'proposed': 34}}, fish_seats={5})
    core = _StubPolicy(fb)
    pol = PostflopGuardPolicy(FishPreflop(core, steal=False), river_solver_fish_nobluff='air')
    assert core_policy(pol) is core
    assert stack_press.act(pol, obs, (136,)) == 'call'
    assert pol.fallback is fb
    assert fb.last['postflop_guard']['tag'] == 'river_solver_fish_nobluff_air'


def test_river_raise_guard_one_pair_and_capped_modes():
    # Live hand 01541437 pattern: AK top pair on paired board facing river raise
    obs_tp = Observation(
        player=2, position=2, hole=('As', 'Kc'), board=('3c', 'Qh', 'Td', 'Ts', 'Ah'),
        stacks=(200, 200, 150, 200, 200, 100), active=(False, False, True, False, False, True),
        pot=191, call=52, street=3, legal=('call', 'fold'),
        history=((2, 2, 3, 52, 35, 0), (5, 5, 3, 104, 87, 52)),
    )
    pol_1p = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), river_raise_guard='one_pair')
    assert pol_1p.act(obs_tp) == 'fold'
    assert pol_1p.guard_counts['river_raise_fold_one_pair'] == 1

    # Tiny min-click (<4 normalized chips) is preserved
    obs_tiny = replace(obs_tp, pot=100, call=2)
    pol_tiny = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), river_raise_guard='one_pair')
    assert pol_tiny.act(obs_tiny) == 'call'

    # Live hand 7a045bf2 pattern: 44 bottom set on 4-straight 5-2-3-4-T facing huge river raise
    obs_set_4str = Observation(
        player=2, position=2, hole=('4s', '4d'), board=('5d', '2h', '3d', '4c', 'Th'),
        stacks=(200, 200, 800, 200, 200, 0), active=(False, False, True, False, False, True),
        pot=1336, call=676, street=3, legal=('call', 'fold'),
        history=((2, 2, 3, 220, 220, 0), (5, 5, 3, 896, 440, 220)),
    )
    # 'one_pair' preserves strong set, 'capped' folds capped strong hand (pct ~ 0.68 < 0.82)
    pol_1p_set = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), river_raise_guard='one_pair')
    assert pol_1p_set.act(obs_set_4str) == 'call'
    pol_cap = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), river_raise_guard='capped')
    assert pol_cap.act(obs_set_4str) == 'fold'
    assert pol_cap.guard_counts['river_raise_fold_capped_strong'] == 1

    # Strong non-capped hand (pct >= 0.90, e.g. top set on dry board) is NEVER folded even in 'capped'
    obs_nut_set = replace(obs_set_4str, hole=('As', 'Ad'), board=('Ah', '7c', '2d', '9s', '3h'))
    pol_cap2 = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), river_raise_guard='capped')
    assert pol_cap2.act(obs_nut_set) == 'call'


def test_extreme_overbet_guard_blocks_50x_shove_preserves_normal_calls_and_draws():
    # Live hand 1a06c5ee: 50x pot turn shove (547 into 11 pot) with second pair KQ on A-K-2-2
    obs_50x = Observation(
        player=5, position=5, hole=('Qc', 'Kd'), board=('Ah', 'Ks', '2h', '2c'),
        stacks=(0, 0, 200, 200, 200, 547), active=(False, True, False, False, False, True),
        pot=558, call=547, street=2, legal=('call', 'fold'),
        history=((1, 1, 2, 547, 11, 0),),
    )
    pol = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), extreme_overbet_guard=True)
    assert pol.act(obs_50x) == 'fold'
    assert pol.guard_counts['extreme_overbet_fold_non_strong'] == 1

    # Preserves normal big pot call (0.47x pot = 336 into 712 pot, JJ overpair)
    obs_normal = replace(obs_50x, hole=('Jh', 'Js'), board=('4d', '7c', 'Td', '4h'), pot=1048, call=336)
    pol2 = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), extreme_overbet_guard=True)
    assert pol2.act(obs_normal) == 'call'

    # Preserves 3.15x pot call with pair+OESD (f57ace0f)
    obs_3x_draw = replace(obs_50x, hole=('Qc', 'Jc'), board=('5h', 'Qh', 'Ts', 'Kh'), pot=332, call=252)
    pol3 = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), extreme_overbet_guard=True)
    assert pol3.act(obs_3x_draw) == 'call'

    # Preserves strong hand (trips) even vs 50x shove
    obs_trips = replace(obs_50x, hole=('2d', '9s'))
    pol4 = PostflopGuardPolicy(_StubPolicy(_StubFallback('call')), extreme_overbet_guard=True)
    assert pol4.act(obs_trips) == 'call'


def test_river_solver_no_fish_inflate_and_recommended_preset():
    # Live hand ca64bf0b pattern: river_solver proposes 125, fish_size inflates to 250
    obs = Observation(
        player=2, position=2, hole=('9s', 'Kd'), board=('Kh', 'Js', 'Qh', '3d', 'Jd'),
        stacks=(200, 200, 400, 200, 200, 400), active=(False, False, True, False, False, True),
        pot=250, call=0, street=3, legal=('call', 125, 250),
        history=((2, 2, 0, 5, 3, 2), (5, 5, 0, 'call', 8, 5)),
    )
    fb = _StubFallback(
        250,
        last={'river_solver': {'baseline': 'call', 'proposed': 125}, 'fish_size': True},
        fish_seats={5},
    )
    pol = PostflopGuardPolicy(_StubPolicy(fb), config=RECOMMENDED_GUARD_CONFIG)
    assert pol.act(obs) == 125
    assert pol.guard_counts['river_solver_no_fish_inflate'] == 1

    # When baseline itself already wanted to bet (not a check->bet override), fish_size stays intact
    fb_val = _StubFallback(
        250,
        last={'river_solver': {'baseline': 125, 'proposed': 125}, 'fish_size': True},
        fish_seats={5},
    )
    pol_val = PostflopGuardPolicy(_StubPolicy(fb_val), config=RECOMMENDED_GUARD_CONFIG)
    assert pol_val.act(obs) == 250
    assert pol_val.guard_overrides == 0

    # Default PostflopGuardConfig must remain strictly all-off
    default_cfg = PostflopGuardConfig()
    assert not default_cfg.any_enabled()
    assert all(not v for v in default_cfg.to_dict().values())


def test_every_guard_combo_always_returns_legal_action():
    cfg = PostflopGuardConfig(
        river_board_plays_guard=True,
        river_solver_fish_nobluff='non_tp',
        river_solver_no_fish_inflate=True,
        river_solver_no_air_call=True,
        river_raise_guard='capped',
        extreme_overbet_guard=True,
        river_probe_defend=True,
        multiway_fish_raise_guard=True,
    )
    pol = PostflopGuardPolicy(_dummy_history_policy(), config=cfg)
    fish = NoCodeFish(seed=13)
    for seed in range(50):
        pol.rng.seed(f'legal:{seed}')
        g = FastGame(seed, button=5, stacks=[250 * BIG_BLIND] * 6, lean=1)
        while g.live:
            o = g.observe()
            if o.position == 0:
                pol.fallback.fish_seats = {1, 2, 3, 4, 5}
                action = stack_press.act(pol, o, (), history_complete=True)
                assert action in o.legal
            else:
                action = fish.act(o, g)
            g.history.append((o.player, o.position, o.street, action, o.pot, o.call))
            g.act(action, checked=False)

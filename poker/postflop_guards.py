"""Narrow, opt-in (default-off) postflop guard adapter for Triplo v8-fast.

Wraps an existing policy (such as ``FishPreflop(HistoryPolicy(...))``) via the
same delegation pattern as ``poker.fish_preflop.FishPreflop`` so baseline
behavior, RNG streams, ``stack_press``, ``fallback.profiles``, and
``fallback.fish_seats`` stay completely unchanged when all flags are off.

Strictly preserves the private-hole-card boundary: uses only hero's own hole
cards, public state (``Observation``), and public fallback diagnostics
(``fallback.is_fish``, ``fallback.last``). Never accesses simulator state or
opponent private cards, and always returns an action in ``o.legal``.
"""
from dataclasses import asdict, dataclass

from .equity_policy import private_strength
from .equity_pricing import draw_outs, strength_table
from .fast_eval import CARD_ID, evaluate


@dataclass(frozen=True)
class PostflopGuardConfig:
    """All guards default to False so the baseline policy is preserved verbatim."""
    river_board_plays_guard: bool = False
    river_solver_fish_nobluff: object = False   # False | 'air' | 'non_tp' (True == 'air')
    river_solver_no_fish_inflate: bool = False
    river_solver_no_air_call: bool = False
    river_raise_guard: object = False           # False | 'one_pair' | 'one_pair_fish' | 'capped' (True == 'one_pair')
    extreme_overbet_guard: bool = False
    river_probe_defend: bool = False
    multiway_fish_raise_guard: bool = False

    def any_enabled(self):
        return any((
            self.river_board_plays_guard,
            self.river_solver_fish_nobluff,
            self.river_solver_no_fish_inflate,
            self.river_solver_no_air_call,
            self.river_raise_guard,
            self.extreme_overbet_guard,
            self.river_probe_defend,
            self.multiway_fish_raise_guard,
        ))

    def to_dict(self):
        return asdict(self)


# Experimental opt-in preset; the components were screened separately.
# The combined preset and any subsequent fixes require direct paired evaluation.
RECOMMENDED_GUARD_CONFIG = PostflopGuardConfig(
    river_solver_fish_nobluff='air',
    river_solver_no_fish_inflate=True,
    extreme_overbet_guard=True,
)


def unwrap_policy(policy):
    """Unwrap nested policy wrappers (PostflopGuardPolicy, FishPreflop) to the core policy."""
    seen = set()
    cur = policy
    while hasattr(cur, 'inner') and id(cur) not in seen:
        seen.add(id(cur))
        cur = cur.inner
    return cur


class PostflopGuardPolicy:
    """Opt-in postflop guard wrapper; bit-for-bit identical to ``inner`` when all flags are off."""

    _OWN_ATTRS = frozenset({'inner', 'config', 'guard_overrides', 'guard_counts', 'last_guard'})

    def __init__(self, inner, config=None, **kwargs):
        if config is not None and kwargs:
            raise ValueError('pass either config or keyword flags, not both')
        cfg = config if config is not None else PostflopGuardConfig(**kwargs)
        object.__setattr__(self, 'inner', inner)
        object.__setattr__(self, 'config', cfg)
        object.__setattr__(self, 'guard_overrides', 0)
        object.__setattr__(self, 'guard_counts', {})
        object.__setattr__(self, 'last_guard', None)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN_ATTRS:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def _record(self, tag, original, revised):
        self.guard_overrides += 1
        self.guard_counts[tag] = self.guard_counts.get(tag, 0) + 1
        self.last_guard = dict(tag=tag, original=original, revised=revised)
        # Stack Press temporarily proxies the fallback; persist diagnostics on
        # the actual fallback so they survive removal of that proxy.
        fb = unwrap_policy(getattr(self.inner, 'fallback', None))
        if fb is not None and isinstance(getattr(fb, 'last', None), dict):
            fb.last = dict(fb.last, postflop_guard=self.last_guard)

    def _is_fish(self, pos):
        fb = getattr(self.inner, 'fallback', None)
        if fb is None:
            return False
        if hasattr(fb, 'is_fish'):
            return bool(fb.is_fish(pos))
        return False

    def _all_fish(self, o):
        acting = [i for i, a in enumerate(o.active) if a and i != o.position and o.stacks[i] > 0]
        return bool(acting) and all(self._is_fish(i) for i in acting)

    def act(self, o, **kwargs):
        object.__setattr__(self, 'last_guard', None)
        if not self.config.any_enabled() or not o.street:
            return self.inner.act(o, **kwargs)

        core = unwrap_policy(self.inner)
        sg_before = getattr(core, 'safeguards', 0)
        action = self.inner.act(o, **kwargs)
        # Never override hard poker invariants (e.g. nuts river safeguard).
        if getattr(core, 'safeguards', 0) > sg_before:
            return action

        revised, tag = self._evaluate_guards(o, action)
        if revised is not None and revised != action and revised in o.legal:
            self._record(tag, action, revised)
            return revised
        return action

    def _evaluate_guards(self, o, action):
        cfg = self.config
        fb = getattr(self.inner, 'fallback', None)
        ef = getattr(fb, 'last', None) or {}
        hole_i = tuple(CARD_ID[c] for c in o.hole)
        board_i = tuple(CARD_ID[c] for c in o.board)
        strong, top_pair, pair = private_strength(hole_i, board_i)
        # ``pair`` means a hole-card pair contribution, not made-hand strength:
        # a straight or flush can have no pair. Never classify those as air.
        air = not pair and not strong and (evaluate(hole_i + board_i) >> 20) < 4
        board_plays = (o.street == 3 and len(board_i) == 5
                       and evaluate(hole_i + board_i) == evaluate(board_i))
        st_bets = [h for h in o.history if h[2] == o.street and isinstance(h[3], int)]
        pot_before = max(1, o.pot - o.call)
        bet_frac = (o.call / pot_before) if o.call > 0 else 0.0

        # 1. River board-plays guard (literal river_solver bug + calling river raises playing board)
        if cfg.river_board_plays_guard and o.street == 3 and board_plays:
            if not o.call and isinstance(action, int) and 'call' in o.legal:
                return 'call', 'river_board_plays_check'
            if o.call > 0 and action == 'call' and 'fold' in o.legal:
                if len(st_bets) >= 2 and any(h[1] == o.position for h in st_bets):
                    return 'fold', 'river_board_plays_fold_raise'

        # 2. River solver check->bet suppression against calling stations
        rs = ef.get('river_solver') if isinstance(ef, dict) else None
        if o.street == 3 and not o.call and rs and rs.get('baseline') == 'call' and isinstance(rs.get('proposed'), int):
            if cfg.river_solver_fish_nobluff and isinstance(action, int) and self._all_fish(o):
                mode = 'air' if cfg.river_solver_fish_nobluff is True else cfg.river_solver_fish_nobluff
                if mode == 'air' and air and 'call' in o.legal:
                    return 'call', 'river_solver_fish_nobluff_air'
                if mode == 'non_tp' and not strong and not top_pair and 'call' in o.legal:
                    return 'call', 'river_solver_fish_nobluff_non_tp'
            if (cfg.river_solver_no_fish_inflate and isinstance(action, int)
                    and ef.get('fish_size') and rs['proposed'] < action and rs['proposed'] in o.legal):
                return rs['proposed'], 'river_solver_no_fish_inflate'

        # 3. River solver fold->call with air suppression
        if (cfg.river_solver_no_air_call and o.street == 3 and o.call > 0
                and action == 'call' and 'fold' in o.legal
                and rs and rs.get('baseline') == 'fold' and rs.get('proposed') == 'call'
                and air):
            return 'fold', 'river_solver_no_air_call'

        # 4. Facing a river raise after hero already bet on the river
        if (cfg.river_raise_guard and o.street == 3 and o.call > 0
                and action == 'call' and 'fold' in o.legal
                and len(st_bets) >= 2 and any(h[1] == o.position for h in st_bets)):
            mode = 'one_pair' if cfg.river_raise_guard is True else cfg.river_raise_guard
            raiser = st_bets[-1][1]
            nontrivial = o.call >= 4 and bet_frac >= 0.15
            if nontrivial:
                if mode == 'one_pair_fish':
                    if not strong and self._is_fish(raiser):
                        return 'fold', 'river_raise_fold_one_pair_fish'
                elif mode in ('one_pair', 'capped'):
                    if not strong:
                        return 'fold', 'river_raise_fold_one_pair'
                    if mode == 'capped':
                        pct = strength_table(tuple(sorted(board_i)))[tuple(sorted(hole_i))]
                        if pct < 0.82 and (bet_frac >= 0.50 or o.call >= 100):
                            return 'fold', 'river_raise_fold_capped_strong'

        # 5. Extreme flop/turn overbet guard (extends river call>200 non-strong guard to >=4x pot >50BB)
        if (cfg.extreme_overbet_guard and o.street in (1, 2)
                and o.call > 100 and action == 'call' and 'fold' in o.legal
                and bet_frac >= 4.0 and not strong):
            if draw_outs(hole_i, board_i) < 8:
                return 'fold', 'extreme_overbet_fold_non_strong'

        # 6. Experimental: river probe defense against non-fish after checked turn
        if (cfg.river_probe_defend and o.street == 3 and o.call > 0
                and action == 'fold' and 'fold' in o.legal and 'call' in o.legal
                and sum(o.active) == 2 and o.call <= 200 and bet_frac <= 0.85
                and pair and not board_plays and len(st_bets) == 1):
            turn_bets = any(h[2] == 2 and isinstance(h[3], int) for h in o.history)
            bettor = st_bets[0][1]
            if not turn_bets and not self._is_fish(bettor) and 'equity' in ef and 'pot_odds' in ef:
                if ef['equity'] - ef.get('standard_error', 0.0) >= ef['pot_odds']:
                    return 'call', 'river_probe_defend_call'

        # 7. Experimental: multiway low-equity top-pair fish_raise cap
        if (cfg.multiway_fish_raise_guard and o.street in (1, 2)
                and o.call > 0 and isinstance(action, int) and 'call' in o.legal
                and ef.get('fish_raise') and not strong and sum(o.active) >= 3
                and ef.get('equity', 1.0) < 0.55):
            return 'call', 'multiway_fish_raise_to_call'

        return None, None

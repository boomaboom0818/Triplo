"""Experimental v10 successors. No candidate is enabled by default.

All inputs are Observation/public profiles. These components never read a
simulator game, hidden opponent cards, or a future result.
"""
from collections import Counter
from functools import lru_cache
from math import exp, log2, sqrt

from .equity_policy import _board_classes
from .fish_preflop import hand_rank
from .rule_opponents import chen


def pressure_features(o, pos):
    """Per-street size/raise-count evidence from the public raise-to ledger."""
    bets = [1, 2, 0, 0, 0, 0]
    street = 0
    counts = Counter()
    features = {}
    for _, actor, st, action, pot, call in o.history:
        if st != street:
            bets = [0] * len(o.stacks)
            street = st
        if isinstance(action, int):
            extra = max(0, action - bets[actor] - call)
            fraction = extra / max(1, pot + call)
            bets[actor] = action
            if st > 0:
                counts[st] += 1
                if actor == pos:
                    evidence = max(0., log2(max(1., fraction))) + .5 * max(0, counts[st] - 1)
                    features[st] = max(features.get(st, 0.), min(3., evidence))
        elif action == 'call':
            bets[actor] += call
    return tuple(sorted((s, round(v, 3)) for s, v in features.items() if v > 0))


@lru_cache(maxsize=256)
def tilt_range(pairs, cumulative, board, features, strength):
    classes = [(_board_classes(board[:s + 2]), evidence) for s, evidence in features]
    total = 0.
    weights = []
    previous = 0.
    for (a, b), end in zip(pairs, cumulative):
        w = end - previous
        previous = end
        for table, evidence in classes:
            multiplier = (1., .15, -1., -2.)[table[a * 52 + b]]
            w *= exp(strength * evidence * multiplier)
        total += w
        weights.append(total)
    return pairs, tuple(weights), total


class SizeAwareRangeModel:
    def __init__(self, inner, strength=.35, nonfish_only=False):
        self.inner, self.strength, self.nonfish_only = inner, strength, nonfish_only
        self.fish_seats = set()
        self.changed = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def bind(self, names):
        self.inner.bind(names)

    def ranges(self, o, known, board, opponents):
        base = self.inner.ranges(o, known, board, opponents)
        out = []
        for pos, row in zip(opponents, base):
            features = pressure_features(o, pos)
            # The river solver also asks the range provider for hero's public
            # range. Only explicitly bound opponent seats receive this overlay.
            if (pos not in self.inner.positions or not self.strength or not features
                    or self.nonfish_only and pos in self.fish_seats):
                out.append(row)
            else:
                self.changed += 1
                out.append(tilt_range(row[0], row[1], board, features, self.strength))
        return out


class CandidatePolicy:
    """Transparent shadow or active policy overlays, each independently selectable."""
    _OWN = frozenset(('inner', 'fourbet_price', 'exploit', 'multiway_cap', 'thin_value',
                      'shadow', 'changes', 'opportunities', 'last_change'))

    def __init__(self, inner, fourbet_price=None, exploit=None, multiway_cap=False,
                 thin_value=False, shadow=False):
        for k, v in dict(inner=inner, fourbet_price=fourbet_price, exploit=exploit,
                         multiway_cap=multiway_cap, thin_value=thin_value, shadow=shadow,
                         changes=Counter(), opportunities=Counter(), last_change=None).items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def replacements(self, o, action):
        out = {}
        raises = [h for h in o.history if h[2] == 0 and isinstance(h[3], int)]
        if (not o.street and action == 'fold' and self.fourbet_price is not None
                and o.call and 'call' in o.legal and len(raises) == 3
                and raises[1][1] == o.position and raises[-1][1] != o.position
                and sum(o.active) == 2 and o.call / (o.pot + o.call) <= self.fourbet_price
                and hand_rank(o.hole) <= .30 and o.call <= 60):
            out['fourbet'] = 'call'
        if self.exploit is not None:
            proposed = self.exploit.propose(o, action)
            if proposed is not None:
                out['steal'] = proposed
        ef = getattr(self.fallback, 'last', None) or {}
        if (self.multiway_cap and o.street in (1, 2) and isinstance(action, int)
                and ef.get('fish_raise') and sum(o.active) >= 3
                and ef.get('equity', 1.) < .55 and 'call' in o.legal):
            from .equity_policy import private_strength
            from .fast_eval import CARD_ID
            strong = private_strength(tuple(CARD_ID[c] for c in o.hole), tuple(CARD_ID[c] for c in o.board))[0]
            if not strong:
                out['multiway'] = 'call'
        if (self.thin_value and o.street == 3 and action == 'call' and not o.call
                and ef.get('river_solver', {}).get('proposed') == 'call'
                and isinstance(ef['river_solver'].get('baseline'), int)
                and self.fallback._all_fish(o) and ef.get('equity', 0.) >= .75):
            baseline = ef['river_solver']['baseline']
            if baseline in o.legal:
                out['thin'] = baseline
        return out

    def act(self, o, **kwargs):
        action = self.inner.act(o, **kwargs)
        object.__setattr__(self, 'last_change', None)
        proposed = self.replacements(o, action)
        self.opportunities.update(proposed.keys())
        if proposed and not self.shadow:
            tag, revised = next(iter(proposed.items()))
            if revised in o.legal and revised != action:
                self.changes[tag] += 1
                object.__setattr__(self, 'last_change', (tag, action, revised))
                return revised
        return action


class FoldExploit:
    """Conservative joint-fold screen using public first-open response counts.

    The supplied map is fitted on disjoint training deals. No blanket widening
    is performed; all remaining seats must have sufficient fold evidence.
    """
    def __init__(self, counts, names=None):
        self.counts, self.names = counts, names or {}

    def bind(self, names):
        self.names = names

    def propose(self, o, action):
        if (o.street or action != 'fold' or o.position not in (4, 5)
                or not o.call or not all(h[3] == 'fold' for h in o.history if h[2] == 0)
                or chen(o.hole) < (5.5 if o.position == 4 else 4.5)):
            return None
        behind = [i for i, a in enumerate(o.active) if a and i != o.position and o.stacks[i] > 0]
        joint = 1.
        for pos in behind:
            n, folds = self.counts.get(self.names.get(pos), (0, 0))
            if n < 100:
                return None
            # Beta prior + one-sided conservative normal bound. Confirmation
            # still tests full trajectories, not this zero-equity approximation.
            p = (folds + 3.) / (n + 6.)
            joint *= max(0., p - 1.645 * sqrt(p * (1-p) / (n + 6.)))
        raises = [a for a in o.legal if isinstance(a, int)]
        target = min(raises, key=lambda a: abs(a-5)) if raises else None
        if target is None or target != 5 or not behind:
            return None
        return target if joint > target / (o.pot + target) + .03 else None

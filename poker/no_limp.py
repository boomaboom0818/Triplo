"""Opt-in No Limp: never open-limp when first to voluntarily enter the pot.

Tested and rejected for live use: it lost to exact v9 in paired simulation
(docs/NO-LIMP.md). Kept, off by default, so the experiment can be repeated.

The learned preflop policy (``HistoryPolicy``) samples a mixed strategy that often
calls the big blind first-in (Triplo v9 live: 30% of first-in entries, premiums
included). OpenPoker's no_code fish almost never limp, open 22-46% and call raises
wide, so a limp mostly invites a raise and a bloated pot out of position.

``NoLimp`` wraps the learned policy. Only when the learned row produced a first-in
limp -- preflop, every earlier preflop action a fold (live padding is folds too),
hero not in the big blind, a call price to pay -- does it replace the call with:

* a raise to the learned row's own most likely open size, if the hand's Chen
  score (``poker.rule_opponents.chen``) is at least the position's floor, otherwise
* ``'fold'``.

Every other decision (including raises and folds sampled by the learned row,
fallback and safeguard actions, over-limps and big-blind checks) is unchanged, and
the policy RNG is consumed exactly as without the wrapper, so paired simulations
stay in step. ``floors`` maps fast-game positions (0 SB, 2 UTG, 3 HJ, 4 CO, 5 BTN)
to a Chen-score floor (Chen ranges from -1.5 to 20); a missing position leaves its
limps unchanged. A pair ``(fold_below, raise_at)`` folds below the first score,
raises at or above the second and keeps the limp in between. The floor ``'row'`` instead drops the call from the learned mix
(raise with the row's raise share of raise + fold, by a deterministic hash).
"""
from hashlib import blake2b

from .rule_opponents import chen

# The best never-limp rule on the tuning seed (docs/NO-LIMP.md): open-raise every
# learned first-in limp (Chen never goes below -1.5). Positional floors that fold
# weaker limps did worse in simulation.
DEFAULT_FLOORS = {0: -2, 2: -2, 3: -2, 4: -2, 5: -2}
DEFAULT_OPEN = 5        # 2.5 BB (chips are half big blinds) if the row has no raise mass


def _core(policy):
    seen = set()
    while hasattr(policy, 'inner') and id(policy) not in seen:
        seen.add(id(policy))
        policy = policy.inner
    return policy


def first_in(o):
    """True when hero may open: preflop, unopened, no limpers, not the big blind."""
    return (not o.street and o.position != 1 and o.call > 0
            and all(h[3] == 'fold' for h in o.history if h[2] == 0))


class NoLimp:
    """Replace learned first-in limps with an open raise or a fold."""

    _OWN = ('inner', 'floors', 'default_open', 'overrides', 'raised', 'folded', 'limps_seen', 'last')

    def __init__(self, inner, floors=None, default_open=DEFAULT_OPEN):
        for k, v in dict(inner=inner, floors=dict(DEFAULT_FLOORS if floors is None else floors),
                         default_open=default_open, overrides=0, raised=0, folded=0, limps_seen=0,
                         last=None).items():
            object.__setattr__(self, k, v)

    # Attribute access (fallback, rng, counters, sums) goes to the wrapped policy, so
    # the client, Stack Press and outer wrappers see the learned policy as before.
    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def open_size(self, o):
        """The learned row's most likely raise-to here, else ``default_open`` or the smallest raise."""
        raises = [a for a in o.legal if isinstance(a, int)]
        if not raises:
            return None
        core = _core(self.inner)
        row = None
        try:
            row = core.sums.get(core.key(o))
        except Exception:
            row = None
        if row and len(row) == len(o.legal):
            weights = {a: w for a, w in zip(o.legal, row) if isinstance(a, int)}
            best = max(raises, key=lambda a: (weights.get(a, 0), -abs(a - self.default_open)))
            if weights.get(best, 0) > 0:
                return best
        return self.default_open if self.default_open in raises else raises[0]

    def act(self, o, **kwargs):
        object.__setattr__(self, 'last', None)
        if not first_in(o):
            return self.inner.act(o, **kwargs)
        core = _core(self.inner)
        before = getattr(core, 'covered', 0)
        action = self.inner.act(o, **kwargs)
        if action != 'call' or getattr(core, 'covered', 0) <= before:
            return action
        object.__setattr__(self, 'limps_seen', self.limps_seen + 1)
        floor = self.floors.get(o.position)
        if floor is None:
            return action
        score = chen(tuple(o.hole))
        if floor == 'row':
            # Drop the call from the learned mix: raise with the row's raise share of
            # raise + fold, chosen by a deterministic hash (no policy RNG draw).
            row = _core(self.inner).sums.get(_core(self.inner).key(o)) or ()
            mass = {'raise': 0., 'fold': 0.}
            for a, w in zip(o.legal, row):
                if isinstance(a, int):
                    mass['raise'] += w
                elif a == 'fold':
                    mass['fold'] += w
            total = mass['raise'] + mass['fold']
            u = int.from_bytes(blake2b(repr((o.hole, o.position, o.stacks)).encode(), digest_size=8).digest(),
                               'big') / (1 << 64)
            strong = total > 0 and u < mass['raise'] / total
        elif isinstance(floor, (tuple, list)):
            # (fold below, raise at or above): hands in between keep the learned limp.
            fold_below, raise_at = floor
            if fold_below <= score < raise_at:
                return action
            strong = score >= raise_at
        else:
            strong = score >= floor
        size = self.open_size(o) if strong else None
        if size is not None:
            new = size
            object.__setattr__(self, 'raised', self.raised + 1)
        elif 'fold' in o.legal:
            new = 'fold'
            object.__setattr__(self, 'folded', self.folded + 1)
        else:
            return action
        object.__setattr__(self, 'overrides', self.overrides + 1)
        object.__setattr__(self, 'last', dict(original='call', action=new, chen=score, floor=floor,
                                              position=o.position))
        return new

"""Opt-in 3-bet discipline against non-fish openers (``--threebet-discipline``).

Live v9 3-bet light (74s, 86o, 52s, K3o, 54o) from the learned street-0 policy
and then folded 81% of the time it was 4-bet. ``FishPreflop`` only acts when
every live opponent is a leaderboard fish, so these light 3-bets come from the
learned rows at mixed tables.

This wrapper keeps every 3-bet when the opener is a leaderboard-weak (fish)
seat. Against any other opener it keeps only value 3-bets (Chen score >=
``value_chen``, by default 99+, AQo+, AJs+, KQs, QJs, JTs). A non-value 3-bet
becomes the learned row's own fold/call mixture with the raise removed (a
deterministic draw, so no policy RNG is consumed), or, without a usable
learned row, a call for hands in the top ``call_width`` of holdings and a fold
otherwise.

``restrict_light=False`` keeps every 3-bet (only the 4-bet rule below acts).
With ``continue_value`` it also calls a 4-bet instead of folding when hero
3-bet a value hand against a non-fish opener and the call price
call/(pot+call) is at most ``continue_price``.

Every other decision goes to the wrapped policy unchanged.
"""
from hashlib import blake2b

from .fish_preflop import hand_rank
from .rule_opponents import chen


def _preflop_raises(o):
    return [h for h in o.history if h[2] == 0 and isinstance(h[3], int)]


class ThreeBetDiscipline:
    _OWN = ('inner', 'value_chen', 'call_width', 'restrict_light', 'continue_value', 'continue_price',
            'overrides', 'continues', 'last_change')

    def __init__(self, inner, value_chen=9.0, call_width=.25, restrict_light=True, continue_value=False,
                 continue_price=.40):
        for k, v in dict(inner=inner, value_chen=value_chen, call_width=call_width,
                         restrict_light=restrict_light, continue_value=continue_value,
                         continue_price=continue_price,
                         overrides=0, continues=0, last_change=None).items():
            object.__setattr__(self, k, v)

    # Attribute access (fallback, rng, counters) goes to the wrapped policy, so the
    # client and Stack Press can swap ``fallback`` exactly as before.
    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def _fish(self, pos):
        fallback = self.inner.fallback
        if hasattr(fallback, 'is_fish'):
            return fallback.is_fish(pos)
        return pos in (getattr(fallback, 'fish_seats', None) or ())

    def _core(self):
        policy, seen = self.inner, set()
        while hasattr(policy, 'inner') and id(policy) not in seen:
            seen.add(id(policy))
            policy = policy.inner
        return policy

    def _learned_row(self, o):
        core = self._core()
        sums = getattr(core, 'sums', None)
        if sums is None or not hasattr(core, 'key'):
            return None
        try:
            row = sums.get(core.key(o))
        except Exception:
            return None
        if not row or len(row) != len(o.legal) or sum(row) <= 0:
            return None
        if getattr(core, 'visits', {}).get(core.key(o), 0) < getattr(core, 'min_visits', 1):
            return None
        return row

    def _u(self, o):
        h = blake2b(repr(('3bet-discipline', o.hole, o.position, o.history)).encode(), digest_size=8).digest()
        return int.from_bytes(h, 'big') / (1 << 64)

    def light_threebet_replacement(self, o, action):
        """The replacement for a light 3-bet against a non-fish opener, else None."""
        if not self.restrict_light or o.street or not isinstance(action, int):
            return None
        raises = _preflop_raises(o)
        if len(raises) != 1 or raises[0][1] == o.position:
            return None
        if self._fish(raises[0][1]) or chen(tuple(o.hole)) >= self.value_chen:
            return None
        row = self._learned_row(o)
        if row is not None:
            weights = {a: w for a, w in zip(o.legal, row) if not isinstance(a, int) and w > 0}
            if not o.call:
                weights.pop('fold', None)
            total = sum(weights.values())
            if total > 0:
                u, acc = self._u(o) * total, 0.0
                for a in ('fold', 'call'):
                    if a in weights:
                        acc += weights[a]
                        if u < acc:
                            return a
                return 'call' if 'call' in weights else 'fold'
        if hand_rank(o.hole) < self.call_width or not o.call or 'fold' not in o.legal:
            return 'call'
        return 'fold'

    def value_continue(self, o, action):
        """'call' instead of folding a value 3-bet to a 4-bet at a fair price, else None."""
        if not self.continue_value or o.street or action != 'fold' or not o.call:
            return None
        raises = _preflop_raises(o)
        if len(raises) != 3 or raises[1][1] != o.position or raises[2][1] == o.position:
            return None
        if self._fish(raises[0][1]) or chen(tuple(o.hole)) < self.value_chen:
            return None
        if o.call / max(1, o.pot + o.call) > self.continue_price:
            return None
        return 'call'

    def act(self, o, **kwargs):
        action = self.inner.act(o, **kwargs)
        object.__setattr__(self, 'last_change', None)
        replacement = self.light_threebet_replacement(o, action)
        if replacement is not None:
            object.__setattr__(self, 'overrides', self.overrides + 1)
            object.__setattr__(self, 'last_change', ('light_3bet', action, replacement))
            return replacement
        replacement = self.value_continue(o, action)
        if replacement is not None:
            object.__setattr__(self, 'continues', self.continues + 1)
            object.__setattr__(self, 'last_change', ('value_continue', action, replacement))
            return replacement
        return action

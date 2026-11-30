"""Learned defense against 3 / 3.5 / 4 BB preflop opens (default-off policy adapter).

The checkpoint's lean menu only opens to 2-2.5 BB, so every open of 3 BB or more lands
on compact keys with no visits and v8-fast answers it with the tight-v1 preflop rules
(or, when only fish are left, FishPreflop's isolation rule). This module replaces that
one decision -- hero's first preflop action facing exactly one 3, 3.5 or 4 BB open --
with a table learned by ``scripts/train_large_open.py``: Monte Carlo regret matching at
the hero node, where every candidate action is played out to the end of the hand with
v8-fast's own continuation (its 4-bet defense and its whole postflop engine), against
fixed opponent models, with common random numbers across actions. The table is
therefore a best response *given* the postflop play that actually runs live
(``learned_postflop`` off), not a preflop strategy that assumes some other postflop.

Nothing here changes the checkpoint or any existing policy:

* ``LargeOpenDefense(inner, table)`` wraps the hero policy (outermost, outside
  ``FishPreflop``). With ``enabled=False``, with no table entry, or in any other spot it
  calls ``inner.act`` unchanged, so it is decision-identical to v8-fast when off.
* By default it only acts where the checkpoint has no usable learned row.
* Actions are always members of ``o.legal``.

Abstraction. Context = (open size bucket, hero seat class, opener class, multiway):
size 3 / 3.5 / 4 BB (6 / 7 / 8 chips); seat ``sb`` / ``bb`` / ``ip`` (any non-blind
seat, which acts after the opener postflop); opener ``fish_iso`` (a leaderboard-weak
opener and every other live seat weak too: FishPreflop's spot), ``fish`` (weak opener,
a regular still live) or ``reg``; ``mw`` 0/1 for cold callers before hero. Hand =
pair/suited/offsuit x 12 Chen-percentile buckets. Lookups back off from the full
context to the context without ``mw``; anything thinner defers to the inner policy.

Opponent-profile hook (reserved for combination with an opponent-range module):
``opener_class(o, opener_pos) -> str | None`` may return a class label (for example
``'reg_wide'``); if the table has that class it is used, else the default class is.
``spot_info(o)`` exposes the parsed context so a postflop range module can widen the
opener's range when a large-open defense line continues.
"""
from bisect import bisect_right
from dataclasses import dataclass
import json
from math import sqrt
from pathlib import Path

from .fish_preflop import hand_rank

SCHEMA = 'large-open-defense-v1'
SIZES = {6: '3', 7: '3.5', 8: '4'}          # open raise-to (chips, 1 chip = 0.5 BB)
ACTIONS = ('fold', 'call', 'raise')
BASE = 'base'                                # training only: whatever the inner policy does
RANK_EDGES = (.03, .06, .10, .15, .21, .28, .36, .45, .55, .67, .80)
MIN_DEPTH = 40                               # effective chips behind (20 BB) to apply


@dataclass(frozen=True)
class Spot:
    size: str
    seat: str
    opener: str
    mw: int
    opener_pos: int
    open_to: int

    def key(self, mw=True):
        return f'{self.size}|{self.seat}|{self.opener}' + (f'|{self.mw}' if mw else '')


def hand_bucket(hole):
    """'p' / 's' / 'o' plus a Chen-percentile bucket (0 = strongest)."""
    kind = 'p' if hole[0][0] == hole[1][0] else 's' if hole[0][1] == hole[1][1] else 'o'
    return f'{kind}{bisect_right(RANK_EDGES, hand_rank(hole))}'


def _default_is_fish(policy):
    fallback = getattr(policy, 'fallback', None)
    if fallback is not None and hasattr(fallback, 'is_fish'):
        return fallback.is_fish
    return lambda i: False


def parse_spot(o, is_fish):
    """The large-open spot for observation ``o``, or None.

    Hero's first preflop decision, facing exactly one raise of 6/7/8 chips made
    first-in (no limps before it), only folds or calls after it, nobody all in,
    and at least MIN_DEPTH effective chips behind.
    """
    if o.street or 'fold' not in o.legal or not o.call:
        return None
    me = o.position
    raises = 0
    opener = open_to = None
    callers = 0
    for h in o.history:
        if h[2] != 0:
            return None
        pos, act = h[1], h[3]
        if pos == me:
            return None
        if isinstance(act, int):
            raises += 1
            opener, open_to = pos, act
        elif act == 'call':
            if opener is None:
                return None              # a limp before the open
            callers += 1
    if raises != 1 or open_to not in SIZES:
        return None
    n = len(o.active)
    if any(o.active[i] and o.stacks[i] <= 0 for i in range(n) if i != me):
        return None
    # Before our first action only our posted blind belongs in the total.
    # Adding the amount owed overstates a short hero's available stack.
    posted = 1 if me == 0 else 2 if me == 1 else 0
    depth = min(o.stacks[me] + posted, o.stacks[opener] + open_to)
    if depth - open_to < MIN_DEPTH:
        return None
    seat = 'sb' if me == 0 else 'bb' if me == 1 else 'ip'
    if is_fish(opener):
        others = [i for i in range(n) if i not in (me, opener) and o.active[i]]
        cls = 'fish_iso' if all(is_fish(i) for i in others) else 'fish'
    else:
        cls = 'reg'
    return Spot(SIZES[open_to], seat, cls, int(callers > 0), opener, open_to)


def raise_target(o, spot):
    """Legal raise-to nearest 3x the open in position, 3.6x out of position (never a jam
    unless it is the only raise)."""
    raises = [a for a in o.legal if isinstance(a, int)]
    if not raises:
        return None
    me = o.position
    jam = o.stacks[me] + (1 if me == 0 else 2 if me == 1 else 0)   # first decision: only blinds posted
    target = spot.open_to * ((3.0 if spot.seat == 'ip' else 3.6) + spot.mw)
    pool = [a for a in raises if a < jam] or raises
    return min(pool, key=lambda a: (abs(a - target), -a))


def to_legal(o, spot, choice):
    if choice == 'fold':
        return 'fold' if 'fold' in o.legal else 'call'
    if choice == 'call':
        return 'call'
    return raise_target(o, spot) or 'call'


def learned_row_usable(policy, o):
    """Would HistoryPolicy.act use a learned row here (preflop, history complete)?"""
    sums = getattr(policy, 'sums', None)
    if sums is None or not getattr(policy, 'learned', True):
        return False
    try:
        key = policy.key(o)
    except Exception:
        return False
    row = sums.get(key)
    return bool(row) and len(row) == len(o.legal) and sum(row) > 0 \
        and policy.visits.get(key, 0) >= policy.min_visits


class LargeOpenTable:
    """Per-(context, hand bucket) statistics from training and the decision rule."""

    def __init__(self, doc):
        if doc.get('schema') != SCHEMA:
            raise ValueError(f'not a {SCHEMA} table')
        self.doc = doc
        self.cells = doc['cells']

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def cell(self, spot, bucket, opener=None):
        for cls_ in ([opener] if opener else []) + [spot.opener]:
            s = Spot(spot.size, spot.seat, cls_, spot.mw, spot.opener_pos, spot.open_to)
            for key in (s.key(True), s.key(False)):
                c = self.cells.get(key, {}).get(bucket)
                if c is not None:
                    return key, c
        return None, None

    @staticmethod
    def choose(c, mode='gated', z=1.0, min_n=30, margin=0.0):
        """'fold' | 'call' | 'raise' | None (None = keep the inner policy's action).

        gated: the action with the best mean, only if its paired advantage over the
               inner policy's action is more than ``z`` standard errors and ``margin`` BB.
        best:  the action with the best mean (ignores uncertainty).
        """
        n = c['n']
        if n < min_n:
            return None
        means = [c['sum'][i] / n for i in range(len(ACTIONS))]
        best = max(range(len(ACTIONS)), key=lambda i: means[i])
        if mode == 'best':
            return ACTIONS[best]
        d, d2 = c['dsum'][best], c['dsq'][best]
        mean = d / n
        var = max(0.0, d2 / n - mean * mean) * n / max(1, n - 1)
        se = sqrt(var / n)
        if mean > margin and mean > z * se:
            return ACTIONS[best]
        return None


class LargeOpenDefense:
    """Default-off wrapper: learned answer to 3-4 BB opens, everything else to ``inner``."""

    _OWN = ('inner', 'table', 'enabled', 'mode', 'z', 'min_n', 'margin', 'only_unlearned', 'contexts',
            'opener_class', 'overrides', 'spots', 'last_spot')

    def __init__(self, inner, table=None, enabled=True, mode='gated', z=2.0, min_n=30, margin=0.0,
                 only_unlearned=True, contexts=None, opener_class=None):
        for k, v in dict(inner=inner, table=table, enabled=enabled and table is not None, mode=mode, z=z,
                         min_n=min_n, margin=margin, only_unlearned=only_unlearned,
                         contexts=None if contexts is None else frozenset(contexts),
                         opener_class=opener_class, overrides=0, spots=0, last_spot=None).items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def spot_info(self, o):
        """Parsed large-open context for ``o`` (None if not a large-open spot)."""
        return parse_spot(o, _default_is_fish(self.inner))

    def decide(self, o):
        """(spot, choice) where choice is None to defer to the inner policy."""
        spot = parse_spot(o, _default_is_fish(self.inner))
        if spot is None:
            return None, None
        if self.only_unlearned and learned_row_usable(self.inner, o):
            return spot, None
        if self.contexts is not None and spot.key(False) not in self.contexts:
            return spot, None
        hint = self.opener_class(o, spot.opener_pos) if self.opener_class else None
        _, c = self.table.cell(spot, hand_bucket(o.hole), hint)
        if c is None:
            return spot, None
        return spot, LargeOpenTable.choose(c, self.mode, self.z, self.min_n, self.margin)

    def act(self, o, **kwargs):
        object.__setattr__(self, 'last_spot', None)
        if self.enabled and not o.street:
            spot, choice = self.decide(o)
            if spot is not None:
                object.__setattr__(self, 'spots', self.spots + 1)
                object.__setattr__(self, 'last_spot', spot)
            if choice is not None:
                object.__setattr__(self, 'overrides', self.overrides + 1)
                return to_legal(o, spot, choice)
        return self.inner.act(o, **kwargs)

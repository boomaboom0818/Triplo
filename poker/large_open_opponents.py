"""Simulated opponents who open 3, 3.5 or 4 BB, with disjoint training and test families.

Live season-17 evidence (docs on origin/feat/triplo-v9, ``scripts/v9_open_report.py``):
fish open 3 BB on 28% of their opens; the 3.5-4 BB openers are a handful of regulars who
open 60-70% from every seat (RoRo/Herqules always 3.5 BB; the Svan bots 2.5 or 4 BB, with
4 BB opens much stronger -- a value-sized tell) and, as the opener facing a 3-bet, call
63%, fold 25%, 4-bet 11%. Rated 'reg'-class bots open 16-35% by seat.

``LargeOpener`` reproduces those preflop shapes with a parameter set (a *family*);
everything it does not script (cold calls, 3-bets of other opens, 4-bet+ pots,
postflop) is delegated to a postflop *style*: the wrapped v7-fast policy (``v7``), the
HUD-exploiter heuristic of scripts/v6_field_benchmark.py (``hud``: small c-bets, barrel
shutdown, tight folds), or the fitted no_code postflop (``nocode``).

TRAIN_FAMILIES are what scripts/train_large_open.py plays against; TEST_FAMILIES are
held-out parameterisations (different widths, tells, 3-bet answers and postflop styles,
including a wide 4 BB opener without a tell and a tight 3.5 BB opener) used only by the
benchmark. ``StickyFish`` is NoCodeFish answering 3-bets as live fish do (call 91%).
"""
from hashlib import blake2b

from .nocode_model import NoCodeFish, _chen_percentiles
from .rule_opponents import chen

# Live big-opener widths by fast-game position (0 = SB, 1 = BB, 2 = UTG ... 5 = BTN).
WIDE = {0: .62, 1: .50, 2: .60, 3: .65, 4: .67, 5: .70}
REG = {0: .27, 1: .15, 2: .16, 3: .19, 4: .27, 5: .35}


def _scale(width, k):
    return {p: min(.95, w * k) for p, w in width.items()}


def _flat(w):
    return {p: w for p in range(6)}


# size: ('fixed', bb) or ('tell', big_bb, small_bb, strong_rank, p_big_if_strong, p_big_if_weak)
# vs3bet: (4-bet below, call below) as shares of the opening range; else fold.
TRAIN_FAMILIES = {
    'fixed35': dict(size=('fixed', 3.5), width=WIDE, vs3bet=(.11, .74), post='v7'),
    'svan': dict(size=('tell', 4.0, 2.5, .20, .75, .15), width=WIDE, vs3bet=(.11, .74), post='v7'),
    'three': dict(size=('fixed', 3.0), width=REG, vs3bet=(.12, .55), post='v7'),
    'tight4': dict(size=('fixed', 4.0), width=_scale(REG, .8), vs3bet=(.15, .60), post='hud'),
}
TEST_FAMILIES = {
    'fixed35_h': dict(size=('fixed', 3.5), width=_scale(WIDE, .9), vs3bet=(.08, .70), post='hud'),
    'svan_h': dict(size=('tell', 4.0, 2.5, .18, .65, .20), width=_scale(WIDE, .95), vs3bet=(.14, .70), post='v7'),
    'three_h': dict(size=('fixed', 3.0), width=_scale(REG, 1.25), vs3bet=(.10, .60), post='hud'),
    'wide4': dict(size=('fixed', 4.0), width=_flat(.45), vs3bet=(.06, .65), post='v7'),
    'tight35': dict(size=('fixed', 3.5), width=_flat(.22), vs3bet=(.14, .55), post='nocode'),
}


def _u(*parts):
    h = blake2b(repr(parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, 'big') / (1 << 64)


def preflop_rank(hole, *salt):
    """Rank in [0, 1) (0 = best): Chen percentile, ties broken by a deterministic hash."""
    table = _chen_percentiles()
    lo = table[chen(tuple(hole))]
    hi = min((v for v in table.values() if v > lo), default=1.)
    return lo + (hi - lo) * _u('rank', tuple(hole), *salt)


def raise_to(game, target):
    """Clamp a raise-to amount to the full (non-lean) legal range of the actor."""
    i = game.actors[0]
    top = max(game.bets)
    hi = game.stacks[i] + game.bets[i]
    lo = min(hi, max(game.raise_size, 2) + top)
    return min(hi, max(lo, int(round(target))))


class StickyFish(NoCodeFish):
    """NoCodeFish, but as the opener facing a 3-bet it calls 91%, folds 2%, 4-bets 7% (live)."""

    def _preflop(self, o, top, lo, hi, to, passive):
        raised = [h for h in o.history if h[2] == 0 and isinstance(h[3], int)]
        if len(raised) == 2 and raised[0][1] == o.position:
            u = self._u(o, 'sticky3b')
            if u < .02:
                return passive
            if lo is not None and u < .09:
                return to(top * 2.3)
            return 'call'
        return super()._preflop(o, top, lo, hi, to, passive)


class LargeOpener:
    """A regular who opens big; ``inner`` is a v7-fast HistoryPolicy for everything unscripted.

    ``act(o, game)`` returns a scripted action or None (None = let the caller run the
    inner policy through the usual client path). Postflop style ``hud``/``nocode`` is
    scripted here too.
    """

    def __init__(self, inner, family, salt=''):
        self.inner, self.family, self.salt = inner, family, salt
        self.params = dict(TRAIN_FAMILIES, **TEST_FAMILIES)[family]
        self._hud = None
        self._nocode = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def open_size(self, hole, pos, r):
        size = self.params['size']
        if size[0] == 'fixed':
            return size[1]
        _, big, small, strong_rank, p_strong, p_weak = size
        p = p_strong if r < strong_rank else p_weak
        return big if _u('tell', self.family, self.salt, tuple(hole), pos) < p else small

    def act(self, o, game):
        if o.street:
            return self._postflop(o, game)
        raises = [h for h in o.history if h[2] == 0 and isinstance(h[3], int)]
        legal = [a for a in o.legal if isinstance(a, int)]
        r = preflop_rank(o.hole, o.position, self.family, self.salt)
        width = self.params['width'].get(o.position, .3)
        passive = 'call' if not o.call else 'fold'
        if not raises:
            if r >= width or not legal:
                return passive
            limpers = sum(1 for h in o.history if h[2] == 0 and h[3] == 'call')
            bb = self.open_size(o.hole, o.position, r) + limpers
            return raise_to(game, 2 * bb)
        if len(raises) == 2 and raises[0][1] == o.position:
            four, call = self.params['vs3bet']
            q = r / width
            if q < four and legal:
                return raise_to(game, max(game.bets) * 2.3)
            return 'call' if q < call else passive
        return None

    def _postflop(self, o, game):
        style = self.params['post']
        if style == 'v7':
            return None
        raises = [a for a in o.legal if isinstance(a, int)]
        lo, hi = (raises[0], raises[-1]) if raises else (None, None)
        passive = 'call' if not o.call else 'fold'
        if style == 'hud':
            if self._hud is None:
                from scripts.v6_field_benchmark import HudExploiter
                self._hud = HudExploiter()
            return self._hud._postflop(o, game, lo, hi, passive)
        if self._nocode is None:
            self._nocode = NoCodeFish(seed=int(_u('nocode', self.family, self.salt) * 65536))
        top = max(game.bets)

        def to(total):
            return min(hi, max(lo, int(round(total))))
        return self._nocode._postflop(o, top, lo, hi, to, passive)

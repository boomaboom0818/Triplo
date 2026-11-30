"""Opponent-specific equity ranges from public observations only (experimental, opt-in).

Range model v3 (``poker.equity_policy.calibrated_range``) gives every opponent the
same range: the v1 preflop prior (any preflop raiser is weighted toward Chen >= 9)
times population-fitted class multipliers per postflop line. A player who opens
65% of hands, or who raises every flop bet, gets the same postflop range as a
nit. This module fits a per-player profile from public evidence and turns it
into a range for the equity fallback:

* **Preflop width and sizing.** Open, 3-bet, flat and limp frequencies give the
  width of a top-X% (Chen order) range per preflop category; open-raise sizes are
  bucketed and, where a player mixes sizes, shown hands set each bucket's width
  relative to the player's own shown opens (selection bias cancels in the ratio).
* **Postflop aggression.** Per street, the player's rate of each v3 line
  (bet / raise / call / check) re-tilts the population class multipliers: a
  logistic shift of P(line | class) that matches the player's rate, so a
  frequent bettor's bets are less value-heavy and a sticky caller's calls are
  not. Equal rates reproduce the population multipliers exactly.
* **Showdowns.** Only cards a player actually exposed are used: the share of
  shown hands outside the fitted width (a "fuzz" mixture with any-two-cards) and
  the per-bucket size tells. Showdowns over-represent strong hands, so they never
  set a width directly.

Every estimate is shrunk toward the population (pseudo-counts), and the profile
range is mixed with the v3 baseline with weight ``alpha = n / (n + k) * alpha_max``.
No evidence therefore means exactly the v3 range. Nothing here reads hole cards
that were not exposed, simulator state, or the hero's own cards.

API (all opt-in; nothing changes unless a policy's ``RANGE_MODEL`` is replaced):

    book = RangeProfileBook.load(path)            # or fit_book(observations)
    model = ProfileRangeModel(book.profile_for)   # name -> profile (or None)
    attach(policy.fallback, model)                # sets RANGE_MODEL on the instance
    model.bind({position: name, ...})             # before each decision

``ProfileRangeModel.ranges`` has the ``opponent_ranges`` signature; positions with
no profile, or a neutral one, get ``calibrated_range`` verbatim.
"""
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from math import exp, log
from pathlib import Path

from .equity_policy import _board_classes, calibrated_range, line_labels, preflop_weight
from .fast_eval import CARD_ID, NAMES
from .rule_opponents import chen

SCHEMA = 'opponent-ranges-v1'
STREET_NAMES = ('preflop', 'flop', 'turn', 'river')
LINES = ('bet/raise|0', 'bet/raise|1', 'call|1', 'check|0')
OUTCOMES = LINES + ('fold',)
# Unconditional class shares (two pair+, top pair, weaker pair, no pair) of a random
# holding on a random flop / turn / river board; only the logistic re-tilt uses them.
CLASS_PRIOR = {1: (.046, .107, .219, .628), 2: (.098, .095, .269, .538), 3: (.173, .086, .312, .429)}
SIZE_BUCKETS = ('small', 'mid', 'big')
CATEGORIES = ('open', 'threebet', 'flat', 'limp', 'check')


def size_bucket(raise_to_bb):
    return 'small' if raise_to_bb <= 2.75 else 'mid' if raise_to_bb <= 3.75 else 'big'


@dataclass(frozen=True)
class Shrinkage:
    """Pseudo-counts toward the population and the cap on the profile's weight."""
    width: float = 15.0        # preflop frequencies
    lines: float = 50.0        # postflop line rates (per street); selected on live data
    fuzz: float = 10.0         # showdown misses
    size: float = 8.0          # per-bucket showdown ratio
    alpha: float = 30.0        # opportunities for half weight on the profile's preflop range
    alpha_max: float = 1.0
    fuzz_prior: float = .10
    soft: float = .03          # logistic edge of a top-X% range, in percentile units


# -- hand ordering -----------------------------------------------------------

@lru_cache(maxsize=1)
def combo_percentiles():
    """Mid-rank Chen percentile in [0, 1) of every holding, indexed by a * 52 + b (a < b)."""
    combos = list(combinations(range(52), 2))
    scores = {c: chen((NAMES[c[0]], NAMES[c[1]])) for c in combos}
    ordered = sorted(scores.values(), reverse=True)
    total = len(ordered)
    first, count = {}, Counter(ordered)
    for i, s in enumerate(ordered):
        first.setdefault(s, i)
    out = [0.0] * (52 * 52)
    for (a, b), s in scores.items():
        out[a * 52 + b] = out[b * 52 + a] = (first[s] + count[s] / 2) / total
    return tuple(out)


def hand_percentile(cards):
    """Chen percentile of two cards given as names ('Ah', 'Kd') or ids."""
    a, b = (CARD_ID[c] if isinstance(c, str) else c for c in cards)
    return combo_percentiles()[a * 52 + b]


# -- public hand records ---------------------------------------------------------

@dataclass
class PublicHand:
    """One hand as any observer saw it. ``actions`` are (seat, street, kind, raise_to_bb)
    with kind in fold/check/call/raise in table order; ``shown`` holds only exposed cards."""
    hand_id: str
    names: dict
    actions: list
    shown: dict = field(default_factory=dict)
    board: tuple = None
    time: float = 0.0
    exclude: frozenset = frozenset()


def preflop_roles(actions):
    """seat -> (category, open raise-to BB or None) from public preflop actions."""
    raises = 0
    roles = {}
    for seat, street, kind, amount in actions:
        if street != 0:
            continue
        cat, size = roles.get(seat, ('check', None))
        if kind == 'raise':
            if cat not in ('open', 'threebet'):
                cat = 'open' if raises == 0 else 'threebet'
                size = amount if raises == 0 else None
            raises += 1
        elif kind == 'call' and cat == 'check':
            cat = 'limp' if raises == 0 else 'flat'
        roles[seat] = (cat, size)
    return roles


def street_outcomes(actions, street):
    """seat -> outcome on one postflop street, labelled exactly as ``line_labels``."""
    mine = {}
    for seat, st, kind, _ in actions:
        if st == street:
            mine.setdefault(seat, []).append(kind)
    out = {}
    for seat, kinds in mine.items():
        if 'raise' in kinds:
            faced = any(k == 'raise' for s, st, k, _ in actions if st == street and s != seat)
            out[seat] = 'bet/raise|%d' % faced
        elif 'call' in kinds:
            out[seat] = 'call|1'
        elif 'fold' in kinds:
            out[seat] = 'fold'
        else:
            out[seat] = 'check|0'
    return out


# -- evidence ------------------------------------------------------------------

def _empty():
    return dict(hands=0, unopened=0, opens=0, limps=0, faced=0, threebets=0, flats=0,
                sizes={b: 0 for b in SIZE_BUCKETS},
                lines={str(s): {k: 0 for k in OUTCOMES} for s in (1, 2, 3)},
                shown=[])


class RangeObservations:
    """Public-only counts per player name; each hand id is ingested at most once."""

    def __init__(self):
        self.players = {}
        self.seen = set()
        self.sources = []

    def ingest(self, hand):
        if hand.hand_id in self.seen:
            return False
        self.seen.add(hand.hand_id)
        roles = preflop_roles(hand.actions)
        raises = 0
        first = set()
        for seat, street, kind, amount in hand.actions:
            if street != 0:
                break
            name = hand.names.get(seat)
            if seat not in first and name and seat not in hand.exclude:
                first.add(seat)
                p = self.players.setdefault(name, _empty())
                if raises == 0 and kind != 'check':
                    p['unopened'] += 1
                    p['opens'] += kind == 'raise'
                    p['limps'] += kind == 'call'
                    if kind == 'raise' and amount:
                        p['sizes'][size_bucket(amount)] += 1
                elif raises == 1:
                    p['faced'] += 1
                    p['threebets'] += kind == 'raise'
                    p['flats'] += kind == 'call'
            raises += kind == 'raise'
        for seat in {a[0] for a in hand.actions}:
            name = hand.names.get(seat)
            if name and seat not in hand.exclude:
                self.players.setdefault(name, _empty())['hands'] += 1
        for street in (1, 2, 3):
            for seat, outcome in street_outcomes(hand.actions, street).items():
                name = hand.names.get(seat)
                if name and seat not in hand.exclude:
                    self.players.setdefault(name, _empty())['lines'][str(street)][outcome] += 1
        for seat, cards in hand.shown.items():
            name = hand.names.get(seat)
            if not name or seat in hand.exclude or seat not in roles:
                continue
            cat, size = roles[seat]
            pct = hand_percentile(cards)
            self.players.setdefault(name, _empty())['shown'].append(
                [cat, size_bucket(size) if size else None, round(pct, 5), list(cards)])
        return True


# -- profiles ---------------------------------------------------------------------

@dataclass(frozen=True)
class OpponentRangeProfile:
    name: str
    n_hands: int
    widths: tuple            # (category, width) for open / threebet / flat / limp
    bucket_widths: tuple     # (bucket, width) for opens, only when sizes are mixed
    fuzz: float
    alphas: tuple            # (category, alpha)
    line_rates: tuple        # ((street, line, player_rate, population_rate), ...)

    def width(self, cat):
        return dict(self.widths).get(cat)

    def alpha(self, cat):
        return dict(self.alphas).get(cat, 0.0)

    @property
    def neutral(self):
        return (all(a == 0 for _, a in self.alphas)
                and all(abs(p - p0) < 1e-12 for _, _, p, p0 in self.line_rates))


def _rate(count, n, prior, k):
    return (count + k * prior) / (n + k) if n + k > 0 else prior


def population(players):
    tot = Counter()
    lines = {s: Counter() for s in (1, 2, 3)}
    for p in players.values():
        for key in ('unopened', 'opens', 'limps', 'faced', 'threebets', 'flats'):
            tot[key] += p[key]
        for s in (1, 2, 3):
            lines[s].update(p['lines'][str(s)])
    pop = dict(
        open=tot['opens'] / max(1, tot['unopened']) or .25,
        limp=tot['limps'] / max(1, tot['unopened']) or .03,
        threebet=tot['threebets'] / max(1, tot['faced']) or .06,
        flat=tot['flats'] / max(1, tot['faced']) or .20,
        lines={s: {k: lines[s][k] / max(1, sum(lines[s].values())) for k in LINES} for s in (1, 2, 3)},
        n=dict(tot), line_n={s: sum(lines[s].values()) for s in (1, 2, 3)})
    return pop


def fit_profile(name, p, pop, shrink=Shrinkage()):
    k = shrink.width
    open_w = _rate(p['opens'], p['unopened'], pop['open'], k)
    limp_w = _rate(p['limps'], p['unopened'], pop['limp'], k)
    three_w = _rate(p['threebets'], p['faced'], pop['threebet'], k)
    flat_w = _rate(p['flats'], p['faced'], pop['flat'], k)
    widths = (('open', open_w), ('threebet', three_w), ('flat', flat_w), ('limp', limp_w))
    shown = [s for s in p['shown'] if s[0] in ('open', 'threebet', 'flat', 'limp')]
    width_of = dict(widths)
    misses = sum(1 for cat, _, pct, _ in shown if pct > min(1.0, width_of[cat] + .05))
    fuzz = _rate(misses, len(shown), shrink.fuzz_prior, shrink.fuzz)
    # Size tells: only for players who mix open sizes; ratio of mean shown percentile.
    bucket_widths = ()
    opens_total = sum(p['sizes'].values())
    used = [b for b in SIZE_BUCKETS if opens_total and p['sizes'][b] / opens_total >= .10]
    shown_opens = [(b, pct) for cat, b, pct, _ in shown if cat == 'open' and b]
    if len(used) >= 2 and shown_opens:
        overall = sum(pct for _, pct in shown_opens) / len(shown_opens)
        out = []
        for b in used:
            mine = [pct for bb, pct in shown_opens if bb == b]
            ratio = (sum(mine) / len(mine)) / max(overall, 1e-6) if mine else 1.0
            weight = len(mine) / (len(mine) + shrink.size)
            ratio = min(1.6, max(.25, 1 + (ratio - 1) * weight))
            out.append((b, min(1.0, open_w * ratio)))
        bucket_widths = tuple(out)
    alphas = []
    for cat, n in (('open', p['unopened']), ('limp', p['unopened']),
                   ('threebet', p['faced']), ('flat', p['faced'])):
        alphas.append((cat, shrink.alpha_max * n / (n + shrink.alpha) if n else 0.0))
    rates = []
    for s in (1, 2, 3):
        row = p['lines'][str(s)]
        n = sum(row.values())
        for line in LINES:
            p0 = pop['lines'][s][line]
            rates.append((s, line, _rate(row[line], n, p0, shrink.lines), p0))
    return OpponentRangeProfile(name, p['hands'], widths, bucket_widths, fuzz, tuple(alphas), tuple(rates))


class RangeProfileBook:
    """Versioned, persisted profiles plus the population they were shrunk toward."""

    def __init__(self, profiles, pop, shrink=Shrinkage(), meta=None):
        self.profiles = dict(profiles)
        self.population = pop
        self.shrink = shrink
        self.meta = dict(meta or {})

    def profile_for(self, name):
        return self.profiles.get(name)

    def to_json(self):
        return dict(schema=SCHEMA, meta=self.meta, shrinkage=asdict(self.shrink), population=self.population,
                    profiles={n: asdict(p) for n, p in sorted(self.profiles.items())})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(self.to_json(), indent=1, sort_keys=True))
        tmp.replace(path)

    @classmethod
    def from_json(cls, data):
        if data.get('schema') != SCHEMA:
            raise ValueError('incompatible opponent range profiles: %r' % data.get('schema'))
        profiles = {}
        for name, p in data['profiles'].items():
            profiles[name] = OpponentRangeProfile(
                p['name'], p['n_hands'], tuple(tuple(x) for x in p['widths']),
                tuple(tuple(x) for x in p['bucket_widths']), p['fuzz'],
                tuple(tuple(x) for x in p['alphas']), tuple(tuple(x) for x in p['line_rates']))
        pop = data['population']
        pop['lines'] = {int(s): v for s, v in pop['lines'].items()}
        return cls(profiles, pop, Shrinkage(**data['shrinkage']), data.get('meta'))

    @classmethod
    def load(cls, path):
        return cls.from_json(json.loads(Path(path).read_text()))


def fit_book(observations, shrink=Shrinkage(), min_hands=1, meta=None):
    pop = population(observations.players)
    profiles = {name: fit_profile(name, p, pop, shrink)
                for name, p in observations.players.items() if p['hands'] >= min_hands}
    return RangeProfileBook(profiles, pop, shrink, meta)


# -- range construction -----------------------------------------------------------

def _soft_top(pct, width, soft):
    z = (pct - width) / soft
    return 0.0 if z > 40 else 1.0 / (1.0 + exp(z))


@lru_cache(maxsize=512)
def _profile_prior(category, width, low, fuzz, alpha, raised, soft):
    """Mixed preflop weights by a * 52 + b: (1 - alpha) * v1 baseline + alpha * profile,
    each normalized to mean 1 over all holdings."""
    combos = list(combinations(range(52), 2))
    base = [preflop_weight(a, b, raised) for a, b in combos]
    out = [0.0] * (52 * 52)
    if not alpha:
        # Exactly v3's unnormalized prior, so the sampled ranges match bit for bit.
        for (a, b), x in zip(combos, base):
            out[a * 52 + b] = x
        return tuple(out)
    pct = combo_percentiles()
    mean_base = sum(base) / len(base)
    prof = []
    for a, b in combos:
        q = pct[a * 52 + b]
        w = _soft_top(q, width, soft)
        if low:
            # Flats and limps: hands above the raising width are mostly raised instead.
            w -= .75 * _soft_top(q, low, soft)
        prof.append((1 - fuzz) * max(w, 0.0) + fuzz)
    mean_prof = sum(prof) / len(prof)
    for (a, b), x, y in zip(combos, base, prof):
        out[a * 52 + b] = (1 - alpha) * x / mean_base + alpha * y / mean_prof
    return tuple(out)


def _logit(x):
    return log(x / (1 - x))


@lru_cache(maxsize=4096)
def adjusted_factors(factors, street, p, p0):
    """Re-tilt population class multipliers P(class | line) / P(class) for a player
    whose line rate is ``p`` instead of the population's ``p0`` (logistic shift of
    P(line | class) so the class-averaged rate scales by p / p0)."""
    if abs(p - p0) < 1e-12 or p0 <= 0:
        return factors
    prior = CLASS_PRIOR[street]
    q0 = [min(.995, max(.005, f * p0)) for f in factors]
    s0 = sum(w * q for w, q in zip(prior, q0))
    target = min(.995, max(.005, s0 * p / p0))
    lo, hi = -12.0, 12.0
    base = [_logit(q) for q in q0]
    for _ in range(60):
        mid = (lo + hi) / 2
        s = sum(w / (1 + exp(-(z + mid))) for w, z in zip(prior, base))
        lo, hi = (mid, hi) if s < target else (lo, mid)
    d = (lo + hi) / 2
    q = [1 / (1 + exp(-(z + d))) for z in base]
    s = sum(w * x for w, x in zip(prior, q))
    return tuple(f * (x / y) * (s0 / s) for f, x, y in zip(factors, q, q0))


def preflop_category(history, pos):
    """(category, open raise-to BB or None) of one position from an Observation history
    (normalized chips: big blind = 2)."""
    actions = []
    for _, p, street, action, _, call in history:
        if street:
            break
        kind = 'raise' if isinstance(action, int) else 'fold' if action == 'fold' else 'call' if call else 'check'
        actions.append((p, 0, kind, action / 2 if isinstance(action, int) else None))
    return preflop_roles(actions).get(pos, ('check', None))


@lru_cache(maxsize=256)
def profile_range(known, board, prior_key, steps):
    prior = _profile_prior(*prior_key)
    available = [c for c in range(52) if c not in known]
    tables = [(_board_classes(board[:street + 2]), factors) for street, factors in steps]
    pairs, cumulative, total = [], [], 0.0
    for a, b in combinations(available, 2):
        weight = prior[a * 52 + b]
        slot = a * 52 + b
        for classes, factor in tables:
            weight *= factor[classes[slot]]
        total += weight
        pairs.append((a, b)); cumulative.append(total)
    return tuple(pairs), tuple(cumulative), total


def preflop_key(profile, cat, size, raised, soft=Shrinkage.soft):
    """Cache key of ``_profile_prior`` for one opponent's preflop category, or None for v3."""
    alpha = profile.alpha(cat) if cat != 'check' else 0.0
    if alpha <= 0:
        return None
    low = None
    if cat == 'open':
        width = profile.width('open')
        if size and profile.bucket_widths:
            width = dict(profile.bucket_widths).get(size_bucket(size), width)
    elif cat == 'threebet':
        width = profile.width('threebet')
    elif cat == 'flat':
        low = profile.width('threebet')
        width = min(1.0, low + profile.width('flat'))
    else:  # limp
        low = profile.width('open')
        width = min(1.0, low + profile.width('limp'))
    return (cat, round(width, 4), None if low is None else round(low, 4),
            round(profile.fuzz, 4), round(alpha, 4), raised, soft)


def baseline_key(raised, soft=Shrinkage.soft):
    return ('baseline', 0.0, None, 0.0, 0.0, raised, soft)


def range_inputs(profile, o, pos, shrink=Shrinkage()):
    """(prior_key, steps) for one opponent, or None when the result equals v3."""
    from .range_calibration import FACTORS
    raised = any(h[1] == pos and h[2] == 0 and isinstance(h[3], int) for h in o.history)
    cat, size = preflop_category(o.history, pos)
    prior_key = preflop_key(profile, cat, size, raised, shrink.soft)
    rates = {(s, line): (p, p0) for s, line, p, p0 in profile.line_rates}
    steps, changed = [], False
    for street, label in line_labels(o, pos):
        if label not in FACTORS:
            continue
        p, p0 = rates.get((street, label.split('|', 1)[1]), (None, None))
        factors = FACTORS[label]
        if p is not None:
            adjusted = adjusted_factors(factors, street, round(p, 4), round(p0, 4))
            changed |= adjusted is not factors
            factors = adjusted
        steps.append((street, factors))
    if prior_key is None and not changed:
        return None
    return prior_key or baseline_key(raised, shrink.soft), tuple(steps)


class ProfileRangeModel:
    """Drop-in ``RANGE_MODEL`` for the equity fallbacks (v3 semantics + profiles).

    ``lookup`` maps an opponent key (a live name, a simulated seat label) to an
    ``OpponentRangeProfile`` or None. ``bind`` sets position -> key before each
    decision; unbound or unknown positions keep v3 ranges exactly.
    """

    def __init__(self, lookup, shrink=Shrinkage(), preflop=True, postflop=True):
        self.lookup = lookup
        self.shrink = shrink
        self.preflop = preflop
        self.postflop = postflop
        self.positions = {}
        self.used = 0

    def bind(self, positions):
        self.positions = dict(positions or {})

    def profile(self, pos):
        key = self.positions.get(pos)
        profile = self.lookup(key) if key is not None else None
        if profile is None or profile.neutral:
            return None
        if not (self.preflop and self.postflop):
            profile = OpponentRangeProfile(
                profile.name, profile.n_hands, profile.widths, profile.bucket_widths, profile.fuzz,
                profile.alphas if self.preflop else tuple((c, 0.0) for c, _ in profile.alphas),
                profile.line_rates if self.postflop else tuple((s, l, p0, p0) for s, l, _, p0 in profile.line_rates))
        return profile

    def ranges(self, o, known, board, opponents):
        out = []
        for pos in opponents:
            profile = self.profile(pos)
            inputs = range_inputs(profile, o, pos, self.shrink) if profile is not None else None
            if inputs is None:
                pre = any(h[1] == pos and h[2] == 0 and isinstance(h[3], int) for h in o.history)
                out.append(calibrated_range(known, board, pre, line_labels(o, pos)))
            else:
                self.used += 1
                out.append(profile_range(known, board, *inputs))
        return out


def attach(fallback, model):
    """Use ``model`` for this fallback instance's equity ranges (None restores v3)."""
    if model is None:
        fallback.__dict__.pop('RANGE_MODEL', None)
    else:
        fallback.RANGE_MODEL = model
    return fallback


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def range_log_likelihood(prior_key, cards):
    """log P(cards) under a preflop prior (no card removal), for validation."""
    if prior_key is None:
        raise ValueError('prior key required')
    prior = _profile_prior(*prior_key)
    a, b = sorted(CARD_ID[c] if isinstance(c, str) else c for c in cards)
    total = sum(prior[x * 52 + y] for x, y in combinations(range(52), 2))
    return log(max(prior[a * 52 + b], 1e-300) / total)


__all__ = ['PublicHand', 'RangeObservations', 'RangeProfileBook', 'OpponentRangeProfile', 'ProfileRangeModel',
           'Shrinkage', 'fit_book', 'fit_profile', 'attach', 'adjusted_factors', 'preflop_category',
           'hand_percentile', 'range_inputs', 'profile_range']

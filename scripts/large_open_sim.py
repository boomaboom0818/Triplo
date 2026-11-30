"""Shared simulation for the large-open defense trainer and benchmark (portable, one process).

Tables follow scripts/fish_field_benchmark.py exactly (``deal``: hero seat, fish/regular
seats, live fish stacks 30-113 BB, hero and regulars 250 BB, button 5, lean menu for
non-fish seats, measured opponent profiles, ``fish_seats``), and the hero is v8-fast
built exactly as that script's ``v8_fast`` arm. With ``reg_mix=None`` and plain
``NoCodeFish(seed=7)`` a hand here is identical to ``fish_field_benchmark.play``
(tests/test_large_open.py checks it). New: a regular seat may be a ``LargeOpener``
from a named family set, drawn by its own RNG stream so lineups stay paired.

The checkpoint is read from a preflop-only inference cache (scripts/build_preflop_cache.py),
default ``runs/cache/preflop-cache.json`` or ``$TRIPLO_PREFLOP_CACHE``.
"""
from hashlib import blake2b, sha256
import json
import os
from pathlib import Path
from random import Random
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.large_open import parse_spot
from poker.large_open_opponents import LargeOpener
from scripts.build_preflop_cache import load_cache
from scripts.fish_field_benchmark import EXTRA_ARMS, REG_BB, calibrate, deal
from scripts.v6_field_benchmark import ARM_PRESETS, build_policy, hero_act_v5fast

DEFAULT_CACHE = REPO / 'runs' / 'cache' / 'preflop-cache.json'
LIVE_WEIGHTS = {'fish5': .04, 'fish4_reg1': .48, 'fish3_reg2': .40, 'fish2_reg3': .08}


def cache_path(path=None):
    return Path(path or os.environ.get('TRIPLO_PREFLOP_CACHE') or DEFAULT_CACHE)


def load_saved(path=None):
    saved, doc = load_cache(cache_path(path))
    return saved, dict(cache=str(cache_path(path)), source_sha256=doc.get('source_sha256'),
                       schema=doc.get('schema'))


def file_sha(*paths):
    return {str(Path(p).relative_to(REPO)).replace('\\', '/'): sha256(Path(p).read_bytes()).hexdigest()[:16]
            for p in paths}


def build_v8(saved):
    """Triplo v8-fast exactly as fish_field_benchmark's ``v8_fast`` arm."""
    cfg = EXTRA_ARMS['v8_fast']
    return FishPreflop(build_policy(saved, cfg), **cfg['preflop'])


def build_reg(saved):
    return build_policy(saved, ARM_PRESETS['v7_fast'])


def lineup(field, seed, reg_mix=None, families=()):
    """(hero, tags, stacks): ``deal`` plus each regular seat optionally replaced by a family.

    ``reg_mix`` is the probability a regular seat is a large opener; the family is drawn
    uniformly from ``families``. The draw uses its own RNG stream, so the deal is the
    one fish_field_benchmark plays."""
    hero, others, stacks = deal(field, seed)
    tags = others[:hero] + ['hero'] + others[hero:]
    st = stacks[:hero] + [REG_BB] + stacks[hero:]
    if reg_mix:
        rng = Random(f'large-open-regs:{field}:{seed}')
        for i, t in enumerate(tags):
            if t == 'reg' and rng.random() < reg_mix:
                tags[i] = 'lo:' + rng.choice(sorted(families))
    return hero, tags, st


class Seats:
    """Opponent policy objects reused across hands (as the benchmark does)."""

    def __init__(self, saved, fish):
        self.saved, self.fish = saved, fish
        self.regs = [build_reg(saved) for _ in range(3)]
        self.openers = {}

    def assign(self, tags, hero_policy):
        seats, reg_iter = {}, iter(self.regs)
        for i, t in enumerate(tags):
            if t == 'hero':
                seats[i] = hero_policy
            elif t == 'reg':
                seats[i] = next(reg_iter)
            elif t.startswith('lo:'):
                key = (t, i)
                if key not in self.openers:
                    self.openers[key] = LargeOpener(build_reg(self.saved), t[3:], salt=str(i))
                seats[i] = self.openers[key]
            else:
                seats[i] = self.fish
        return seats


def reseed(seats, tags, label):
    for i, t in enumerate(tags):
        if t != 'fish':
            seats[i].rng.seed(f'{label}:{i}')


def decide(seats, tags, game, o, profiles):
    i = o.position
    t = tags[i]
    if t == 'fish':
        return seats[i].act(o, game)
    pol = seats[i]
    pol.fallback.profiles = {} if profiles is None else {
        j: profiles['fish' if tags[j] == 'fish' else 'reg'] for j in range(6) if j != i}
    pol.fallback.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
    if t.startswith('lo:'):
        action = pol.act(o, game)
        if action is not None:
            return action
        return hero_act_v5fast(pol.inner, game, o)[0]
    return hero_act_v5fast(pol, game, o)[0]


def apply(game, o, action):
    game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
    game.act(action, checked=False)


def new_game(seed, tags, stacks):
    return FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in stacks],
                    lean=sum(1 << i for i, t in enumerate(tags) if t != 'fish'))


def play(hero_policy, seats_pool, seed, hero, tags, stacks, profiles, trace=False):
    """One hand; returns dict(net, digest, spot, override, pot). Mirrors fish_field_benchmark.play."""
    seats = seats_pool.assign(tags, hero_policy)
    reseed(seats, tags, f'fish-bench:{seed}')
    game = new_game(seed, tags, stacks)
    trail = []
    spot = None
    overrides = getattr(hero_policy, 'overrides', 0)
    first = True
    while game.live:
        o = game.observe()
        action = decide(seats, tags, game, o, profiles)
        if o.position == hero:
            trail.append((o.street, len(o.history), action))
            if first and not o.street:
                first = False
                s = parse_spot(o, lambda j: tags[j] == 'fish')
                if s is not None:
                    spot = s.key(False) + f'|{tags[s.opener_pos]}'
        apply(game, o, action)
    return dict(net=game.payoffs[hero] / BIG_BLIND,
                digest=blake2b(repr(trail).encode(), digest_size=6).hexdigest(),
                spot=spot, pot=sum(game.paid) / BIG_BLIND,
                override=int(getattr(hero_policy, 'overrides', 0) > overrides),
                trail=trail if trace else None)


def measured_profiles(saved):
    """The same (base, slope) fit fish_field_benchmark uses (deterministic)."""
    return calibrate(saved)


def dump_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))

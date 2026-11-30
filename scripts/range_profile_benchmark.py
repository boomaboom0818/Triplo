"""Paired benchmark: Triplo v8-fast with and without opponent range profiles.

Tables follow ``scripts/fish_field_benchmark.py`` (hero seat, fish stacks 30-113 BB,
hero and regulars 250 BB, deals by seed), with opponents that differ in style so a
per-opponent range can matter:

* ``fish``: sticky no_code fish (NoCodeFish; as the opener facing a 3-bet they call
  91%, fold 2%, 4-bet 7%, as live).
* ``tight``: opens 16-35% by seat to 3 BB, answers 3-bets like live rated regulars.
* ``wide_fixed`` / ``wide_svan``: wide aggressive regulars, open 60-70% from every
  seat (3.5 BB fixed, or 4 BB with most strong hands and 2.5 BB otherwise) and
  barrel: when checked to postflop they bet ~2/3 pot with most hands.
* ``v7``: v7-fast copies (the old benchmark's regulars).

Every non-hero decision outside those overrides is a v7-fast copy's. Regular seats
draw a style per deal from ``REG_MIX``. Hero arms share deals, seats, stacks and
every opponent RNG, so differences are paired.

Profiles are fitted only from public observations of *training* deals (a disjoint
seed range played by v8-fast): action lists, open sizes, and cards exposed at
showdown (the board only when hero saw it, as live). Evaluation deals are never
used for fitting. Profiles are keyed by style (as live profiles are keyed by name).

Arms: ``v8`` (baseline, v8-fast exactly as fish_field_benchmark's ``v8_fast``),
``rp`` (profiles), ``rp_pre`` / ``rp_post`` (preflop / postflop parts only),
``rp_sparse`` (profiles fitted from ``--sparse-deals`` training deals), and
``rp_neutral`` (an empty profile book: must reproduce v8 exactly).
Pairs: ``rp_guards`` (ranges + postflop guards), ``lo_rp`` (large-open defense
+ ranges), ``lo_guards`` (large-open defense + guards). Large-open arms require
``--large-open-table`` and use its frozen z=2 gate. Component usage counts include
the deterministic replay checks as well as evaluation hands.

Runs in one process (no fork on Windows; ~2 GB with the preflop-only cache).

    python scripts/range_profile_benchmark.py --cache runs/range-snapshot/playable-preflop.json \
        --deals 1024 --fields fish4_reg1 fish3_reg2 fish2_reg3 --arms v8 rp rp_neutral --out out.json
"""
import argparse
from collections import Counter
from hashlib import blake2b, sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.fast_eval import NAMES
from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.nocode_model import NoCodeFish, _chen_percentiles
from poker.opponent_ranges import (ProfileRangeModel, PublicHand, RangeObservations, RangeProfileBook, attach,
                                   file_sha256, fit_book)
from poker.rule_opponents import chen
from poker.postflop_guards import PostflopGuardPolicy, RECOMMENDED_GUARD_CONFIG
from poker.large_open import LargeOpenDefense, LargeOpenTable
from scripts.fish_field_benchmark import EXTRA_ARMS, FIELDS, REG_BB, calibrate, deal
from scripts.v6_field_benchmark import ARM_PRESETS, build_policy, hero_act_v5fast

REG_MIX = (('tight', .35), ('wide_fixed', .2), ('wide_svan', .2), ('v7', .25))
OPEN_WIDTH = {0: .62, 1: .50, 2: .60, 3: .65, 4: .67, 5: .70}
VS_3BET = (.11, .74)
REG_WIDTH = {0: .27, 1: .15, 2: .16, 3: .19, 4: .27, 5: .35}
REG_VS_3BET = (.12, .55)
BARREL = {1: .75, 2: .6, 3: .45}       # wide regulars: bet share when checked to
SOURCES = ('poker/opponent_ranges.py', 'poker/equity_policy.py', 'poker/equity_pricing.py',
           'poker/river_solver_fallback.py', 'poker/calibrated_river_solver.py', 'poker/fish_preflop.py',
           'poker/nocode_model.py', 'poker/history_cfr.py', 'poker/fast_game.py',
    'scripts/fish_field_benchmark.py', 'scripts/v6_field_benchmark.py', 'scripts/range_profile_benchmark.py',
    'poker/postflop_guards.py', 'poker/large_open.py')


def _u(*parts):
    h = blake2b(repr(parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, 'big') / (1 << 64)


def _rank(hole, *salt):
    table = _chen_percentiles()
    lo = table[chen(tuple(hole))]
    hi = min((v for v in table.values() if v > lo), default=1.)
    return lo + (hi - lo) * _u('rank', hole, *salt)


class StickyFish(NoCodeFish):
    """NoCodeFish, but as the opener facing a 3-bet it answers as live fish do."""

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


class Regular:
    """A styled regular: preflop opens/3-bet answers and (wide) postflop barrels;
    every other decision is the wrapped v7-fast copy's."""

    def __init__(self, inner, style):
        self.inner, self.style = inner, style

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @staticmethod
    def _raise_to(game, target):
        i = game.actors[0]
        top = max(game.bets)
        hi = game.stacks[i] + game.bets[i]
        lo = min(hi, max(game.raise_size, 2) + top)
        return min(hi, max(lo, target))

    def override(self, o, game):
        if self.style == 'v7':
            return None
        legal = [a for a in o.legal if isinstance(a, int)]
        if o.street:
            if not self.style.startswith('wide') or o.call or not legal:
                return None
            if _u('barrel', o.hole, o.board, o.position, len(o.history)) < BARREL[o.street]:
                return self._raise_to(game, max(game.bets) + int(round(o.pot * .66)))
            return None
        raises = [h for h in o.history if h[2] == 0 and isinstance(h[3], int)]
        r = _rank(o.hole, o.position, self.style)
        width = (REG_WIDTH if self.style == 'tight' else OPEN_WIDTH).get(o.position, .6)
        vs3bet = REG_VS_3BET if self.style == 'tight' else VS_3BET
        passive = 'call' if not o.call else 'fold'
        if not raises:
            limpers = sum(1 for h in o.history if h[2] == 0 and h[3] == 'call' and h[5])
            if r >= width or not legal:
                return passive
            if self.style == 'wide_fixed':
                bb = 3.5 + limpers
            elif self.style == 'tight':
                bb = 3. + limpers
            else:
                strong = _u('svan', o.hole, o.position) < (.75 if r < .2 else .15)
                bb = (4. if strong else 2.5) if not limpers else (3.5 if not strong else 5.) + (limpers - 1)
            return self._raise_to(game, int(round(2 * bb)))
        if len(raises) == 2 and raises[0][1] == o.position:
            q = r / width
            if q < vs3bet[0] and legal:
                return self._raise_to(game, int(round(max(game.bets) * 2.3)))
            return 'call' if q < vs3bet[1] else passive
        return None


def lineup(field, seed):
    hero, others, stacks = deal(field, seed)
    tags = others[:hero] + ['hero'] + others[hero:]
    st = stacks[:hero] + [REG_BB] + stacks[hero:]
    rng = Random(f'range-profile-regs:{field}:{seed}')
    for i, t in enumerate(tags):
        if t == 'reg':
            x, acc = rng.random(), 0.0
            for style, share in REG_MIX:
                acc += share
                if x < acc:
                    tags[i] = style
                    break
            else:
                tags[i] = REG_MIX[-1][0]
    return hero, tags, st


def public_hand(game, tags, hero, seed, hero_saw_river):
    """What any seated observer saw: actions, raise-to sizes, exposed showdown cards."""
    actions = []
    for _, pos, street, action, _, call in game.history:
        kind = 'raise' if isinstance(action, int) else 'fold' if action == 'fold' else 'call' if call else 'check'
        actions.append((pos, street, kind, action / BIG_BLIND if isinstance(action, int) else None))
    shown = {}
    if sum(game.active) >= 2:          # went to showdown: every live hand is exposed
        for pos in range(6):
            if game.active[pos] and pos != hero:
                shown[pos] = tuple(NAMES[c] for c in game.hole[pos])
    board = tuple(NAMES[c] for c in game.board) if hero_saw_river and len(game.board) == 5 else None
    names = {pos: t for pos, t in enumerate(tags) if pos != hero}
    return PublicHand(f'sim:{seed}', names, actions, shown, board, float(seed), frozenset({hero}))


def legal_in_game(game, o, action):
    """Engine legality: menu fold/call, or any raise-to between the min raise and all-in
    (stack press sizes leave the lean menu, as the live client's full menu allows)."""
    if not isinstance(action, int):
        return action in o.legal
    if not game.can_raise():
        return False
    i = game.actors[0]
    hi = game.stacks[i] + game.bets[i]
    lo = min(hi, max(game.raise_size, 2) + max(game.bets))
    return lo <= action <= hi


def play(hero_policy, model, regs, fish, seed, hero, tags, stacks, measured, record=None):
    seats = {}
    used = Counter()
    for i, t in enumerate(tags):
        if t == 'hero':
            seats[i] = hero_policy
        elif t != 'fish':
            seats[i] = regs[t][used[t]]
            used[t] += 1
        if t != 'fish':
            seats[i].rng.seed(f'fish-bench:{seed}:{i}')
    kind = {i: 'fish' if t == 'fish' else 'reg' for i, t in enumerate(tags)}
    game = FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in stacks],
                    lean=sum(1 << i for i, t in enumerate(tags) if t != 'fish'))
    trail, illegal, saw_river = [], 0, False
    while game.live:
        o = game.observe()
        i = o.position
        t = tags[i]
        if t == 'fish':
            action = fish.act(o, game)
        else:
            seat = seats[i]
            action = seat.override(o, game) if t != 'hero' else None
            if action is None:
                fb = seat.fallback
                fb.profiles = {j: measured[kind[j]] for j in range(6) if j != i}
                fb.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
                if t == 'hero' and model is not None:
                    model.bind({j: tags[j] for j in range(6) if j != i})
                action, _ = hero_act_v5fast(seat, game, o)
            if t == 'hero':
                trail.append((o.street, action))
                illegal += not legal_in_game(game, o, action)
                saw_river |= o.street == 3
        game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
        game.act(action, checked=False)
    if record is not None:
        record.ingest(public_hand(game, tags, hero, seed, saw_river or (game.active[hero] and len(game.board) == 5)))
    return game.payoffs[hero] / BIG_BLIND, trail, illegal


def build_hero(saved):
    cfg = EXTRA_ARMS['v8_fast']
    return FishPreflop(build_policy(saved, cfg), **cfg['preflop'])


def build_regs(saved):
    return {s: [Regular(build_policy(saved, ARM_PRESETS['v7_fast']), s) for _ in range(3)] for s, _ in REG_MIX}


def train_book(saved, regs, fish, measured, fields, deals, seed):
    hero = build_hero(saved)
    obs = RangeObservations()
    for f_idx, field in enumerate(fields):
        for k in range(deals):
            s = seed + f_idx * 1_000_000 + k
            h, tags, st = lineup(field, s)
            play(hero, None, regs, fish, s, h, tags, st, measured, record=obs)
    return obs


def est(vals):
    m = mean(vals)
    se = stdev(vals) / sqrt(len(vals)) if len(vals) > 1 else 0.0
    return dict(bb100=round(100 * m, 2), ci95=[round(100 * (m - 1.96 * se), 2), round(100 * (m + 1.96 * se), 2)],
                n=len(vals))


def summarize(rows, base, arm):
    d = [r[arm] - r[base] for r in rows]
    big = [r[arm] - r[base] for r in rows if max(abs(r[arm]), abs(r[base])) >= 50]
    small = [r[arm] - r[base] for r in rows if max(abs(r[arm]), abs(r[base])) < 50]
    cap = [max(-50, min(50, r[arm])) - max(-50, min(50, r[base])) for r in rows]
    return dict(abs=est([r[arm] for r in rows]), delta=est(d), delta_capped50=est(cap),
                big_pot=dict(n=len(big), sum_bb=round(sum(big), 1)),
                small_pot=dict(n=len(small), sum_bb=round(sum(small), 1)),
                changed_hands=sum(r['changed'][arm] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', type=Path, required=True, help="playable policy JSON with a 'policy' key")
    ap.add_argument('--deals', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=730_000_000)
    ap.add_argument('--train-seed', type=int, default=40_000_000)
    ap.add_argument('--train-deals', type=int, default=600, help='training deals per field')
    ap.add_argument('--sparse-deals', type=int, default=20, help='training deals per field for rp_sparse')
    ap.add_argument('--fields', nargs='+', default=['fish4_reg1', 'fish3_reg2', 'fish2_reg3'])
    ap.add_argument('--arms', nargs='+', default=['v8', 'rp', 'rp_neutral'],
                    choices=['v8', 'rp', 'rp_pre', 'rp_post', 'rp_sparse', 'rp_neutral',
                             'guards', 'rp_guards', 'lo', 'lo_rp', 'lo_guards', 'all', 'all_off'])
    ap.add_argument('--book', type=Path, help='use this profile book instead of training (keys = styles)')
    ap.add_argument('--large-open-table', type=Path, help='trained table required for lo/all/all_off arms')
    ap.add_argument('--measured-profiles', type=Path,
                    help='reuse frozen fold-price calibration instead of recalibrating each shard')
    ap.add_argument('--replay', type=int, default=16, help='deals per field replayed to check determinism')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.arms[0] != 'v8':
        ap.error('first arm must be v8')
    if any(a in args.arms for a in ('lo', 'lo_rp', 'lo_guards', 'all', 'all_off')) and args.large_open_table is None:
        ap.error('large-open arms require --large-open-table')
    large_table = LargeOpenTable.load(args.large_open_table) if args.large_open_table else None
    t0 = perf_counter()
    cache_sha = file_sha256(args.cache)
    saved = json.loads(args.cache.read_text())['policy']
    measured = ({k: tuple(v) for k, v in json.loads(args.measured_profiles.read_text()).items()}
                if args.measured_profiles else calibrate(saved))
    print('measured fold profiles', measured, flush=True)
    regs = build_regs(saved)
    fish = StickyFish(seed=7)
    books = {}
    if args.book:
        books['rp'] = RangeProfileBook.load(args.book)
    else:
        obs = train_book(saved, regs, fish, measured, args.fields, args.train_deals, args.train_seed)
        books['rp'] = fit_book(obs, meta=dict(train_seed=args.train_seed, train_deals=args.train_deals))
    if 'rp_sparse' in args.arms:
        obs = train_book(saved, regs, fish, measured, args.fields, args.sparse_deals, args.train_seed + 500_000)
        books['rp_sparse'] = fit_book(obs, meta=dict(train_seed=args.train_seed + 500_000,
                                                     train_deals=args.sparse_deals))
    books['rp_neutral'] = RangeProfileBook({}, books['rp'].population)
    print('trained in %.0fs' % (perf_counter() - t0), flush=True)
    heroes, models = {}, {}
    for arm in args.arms:
        heroes[arm] = build_hero(saved)
        if arm in ('guards', 'rp_guards', 'lo_guards', 'all', 'all_off'):
            from poker.postflop_guards import PostflopGuardConfig
            config = PostflopGuardConfig() if arm == 'all_off' else RECOMMENDED_GUARD_CONFIG
            heroes[arm] = PostflopGuardPolicy(heroes[arm], config=config)
        if arm in ('lo', 'lo_rp', 'lo_guards', 'all', 'all_off'):
            heroes[arm] = LargeOpenDefense(heroes[arm], large_table, z=2.0, enabled=arm != 'all_off')
        if arm in ('v8', 'guards', 'lo', 'lo_guards', 'all_off'):
            models[arm] = None
            continue
        book = books['rp_sparse' if arm == 'rp_sparse' else 'rp_neutral' if arm == 'rp_neutral' else 'rp']
        models[arm] = ProfileRangeModel(book.profile_for, book.shrink,
                                        preflop=arm != 'rp_post', postflop=arm != 'rp_pre')
        attach(heroes[arm].fallback, models[arm])
    base = args.arms[0]
    report = dict(args={k: str(v) for k, v in vars(args).items()}, cache_sha256=cache_sha,
                  sources={p: file_sha256(REPO / p) for p in SOURCES}, measured=measured,
                  reg_mix=REG_MIX, books={k: b.to_json() for k, b in books.items()}, fields={})
    if args.large_open_table:
        report['large_open_table_sha256'] = file_sha256(args.large_open_table)
    if args.measured_profiles:
        report['measured_profiles_sha256'] = file_sha256(args.measured_profiles)
    for f_idx, field in enumerate(args.fields):
        rows = []
        tf = perf_counter()
        for k in range(args.deals):
            s = args.seed + f_idx * 1_000_000 + k
            h, tags, st = lineup(field, s)
            row = dict(seed=s, tags=''.join(t[0] for t in tags), changed={}, illegal=0)
            trails = {}
            for arm in args.arms:
                row[arm], trails[arm], bad = play(heroes[arm], models[arm], regs, fish, s, h, tags, st, measured)
                row['illegal'] += bad
            row['changed'] = {arm: trails[arm] != trails[base] for arm in args.arms}
            rows.append(row)
            if (k + 1) % 256 == 0:
                print(f'  {field} {k + 1}/{args.deals} {perf_counter() - tf:.0f}s', flush=True)
        replay = []
        for row in rows[:args.replay]:
            h, tags, st = lineup(field, row['seed'])
            for arm in args.arms:
                again, _, _ = play(heroes[arm], models[arm], regs, fish, row['seed'], h, tags, st, measured)
                replay.append(again == row[arm])
        out = dict(rows=rows, replay_identical=all(replay), replay_checked=len(replay),
                   illegal=sum(r['illegal'] for r in rows), elapsed_s=round(perf_counter() - tf, 1),
                   arms={arm: summarize(rows, base, arm) for arm in args.arms if arm != base},
                   base=dict(abs=est([r[base] for r in rows])))
        report['fields'][field] = out
        for arm, sm in out['arms'].items():
            print(f"  {field:11} {arm:11} delta {sm['delta']['bb100']:+7.1f} {sm['delta']['ci95']} "
                  f"capped {sm['delta_capped50']['bb100']:+6.1f} changed {sm['changed_hands']}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report))
    pooled = {}
    for arm in args.arms:
        if arm == base:
            continue
        rows = [r for f in report['fields'].values() for r in f['rows']]
        pooled[arm] = summarize(rows, base, arm)
    report['pooled_equal_weight'] = pooled
    report['model_uses'] = {arm: m.used for arm, m in models.items() if m is not None}
    report['component_usage'] = {}
    report['component_usage_includes_replays'] = True
    for arm, hero in heroes.items():
        counts = {}
        layer = hero
        while layer is not None:
            if isinstance(layer, LargeOpenDefense):
                counts['large_open_overrides'] = layer.overrides
            elif isinstance(layer, PostflopGuardPolicy):
                counts['postflop_guard_overrides'] = layer.guard_overrides
            elif isinstance(layer, FishPreflop):
                counts['fish_preflop_overrides'] = layer.overrides
            layer = getattr(layer, 'inner', None)
        report['component_usage'][arm] = counts
    report['elapsed_s'] = round(perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report))
    digest = sha256(json.dumps([[r[a] for a in args.arms] for f in report['fields'].values() for r in f['rows']]).encode())
    print(json.dumps(dict(pooled=pooled, model_uses=report['model_uses'], returns_sha256=digest.hexdigest(),
                          elapsed_s=report['elapsed_s']), indent=1), flush=True)


if __name__ == '__main__':
    main()

"""Paired benchmark: Triplo v9 exactly vs v9 + No Limp variants (docs/NO-LIMP.md).

Tables follow ``scripts/fish_field_benchmark.py`` (fields fish5 / fish4_reg1 /
fish3_reg2 / fish2_reg3, hero seat by seed, fish stacks 30-113 BB, hero and
regulars 250 BB). Fish are ``StickyFish`` (NoCodeFish answering 3-bets as live,
as in the v9 confirmation). Regulars are v9-exact copies. The hero is v9 exactly
as ``scripts/openpoker_client.py`` builds it from the live flags (v8-fast fallback
and fish exploit, frozen range book, postflop guards, large-open defense z=2);
candidate arms add ``poker.no_limp.NoLimp`` around the learned policy, as
``--no-limp`` does live.

Arms only differ once the hero's learned policy limps first-in, and every seat's
RNG is reseeded per deal, so each deal is played by the v9 baseline (with a
detect-only NoLimp, which never changes an action) and candidates are replayed
only on deals where a learned first-in limp occurred; on the other deals they
equal the baseline. ``--verify N`` fully replays the first N deals per field
with every arm and an unwrapped v9, and fails if that shortcut is ever wrong.

    python -m scripts.no_limp_benchmark --cache runs/nolimp/playable-v64.json \\
        --book artifacts/opponent-ranges/book-sim.json --large-open-table TABLE \\
        --measured-profiles runs/nolimp/measured-profiles.json --deals 2048 --seed 1 --out out.json
"""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.large_open import LargeOpenDefense, LargeOpenTable
from poker.no_limp import NoLimp
from poker.opponent_ranges import ProfileRangeModel, RangeProfileBook, attach, file_sha256
from poker.postflop_guards import PostflopGuardPolicy, RECOMMENDED_GUARD_CONFIG
from scripts.fish_field_benchmark import EXTRA_ARMS, FIELDS, REG_BB, deal
from scripts.range_profile_benchmark import StickyFish, legal_in_game
from scripts.v6_field_benchmark import build_policy, hero_act_v5fast

ALL = (0, 2, 3, 4, 5)
# Chen-score floors by position (0 SB, 2 UTG, 3 HJ, 4 CO, 5 BTN): raise at or above, else fold.
ARMS = {
    'raise_all': {p: -2 for p in ALL},
    'fold_all': {p: 99 for p in ALL},
    'row': {p: 'row' for p in ALL},
    'tight': {0: 7, 2: 9, 3: 8, 4: 7, 5: 6},
    'mid': {0: 6, 2: 7, 3: 7, 4: 6, 5: 5},
    'wide': {0: 5, 2: 6, 3: 5.5, 4: 5, 5: 4},
    'mid_keep_sb': {2: 7, 3: 7, 4: 6, 5: 5},
    'raise_all_keep_sb': {p: -2 for p in (2, 3, 4, 5)},
    'fold_all_keep_sb': {p: 99 for p in (2, 3, 4, 5)},
}


class LimpShyFish(StickyFish):
    """Sensitivity model: facing limpers (no raise yet), half of the would-be
    isolation raises become over-limps, so fewer limps are raised behind."""

    def _preflop(self, o, top, lo, hi, to, passive):
        action = super()._preflop(o, top, lo, hi, to, passive)
        raised = any(h[2] == 0 and isinstance(h[3], int) for h in o.history)
        limped = any(h[2] == 0 and h[3] == 'call' and h[5] for h in o.history)
        if isinstance(action, int) and limped and not raised and self._u(o, 'limp-shy') < .5:
            return 'call'
        return action


FISH_MODELS = {'sticky': StickyFish, 'limp_shy': LimpShyFish}


def build_v9(saved, table, book, floors=False):
    """v9 as the live client wraps it; ``floors`` adds NoLimp ({} = detect only)."""
    cfg = EXTRA_ARMS['v8_fast']
    policy = build_policy(saved, cfg)
    if floors is not False:
        policy = NoLimp(policy, floors=floors)
    policy = FishPreflop(policy, **cfg['preflop'])
    policy = PostflopGuardPolicy(policy, config=RECOMMENDED_GUARD_CONFIG)
    policy = LargeOpenDefense(policy, table, z=2.0)
    model = ProfileRangeModel(book.profile_for, book.shrink)
    attach(policy.fallback, model)
    return policy, model


def no_limp_layer(policy):
    while policy is not None:
        if isinstance(policy, NoLimp):
            return policy
        policy = getattr(policy, 'inner', None)
    return None


def play(hero_seat, regs, fish, seed, hero, tags, stacks, measured):
    """Hero result in BB, hero action trail, illegal count. ``hero_seat`` = (policy, model)."""
    seats = {}
    reg_iter = iter(regs)
    for i, t in enumerate(tags):
        if t == 'hero':
            seats[i] = hero_seat
        elif t == 'v9':
            seats[i] = next(reg_iter)
        if t != 'fish':
            seats[i][0].rng.seed(f'fish-bench:{seed}:{i}')
    kind = {i: 'fish' if t == 'fish' else 'reg' for i, t in enumerate(tags)}
    game = FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in stacks],
                    lean=sum(1 << i for i, t in enumerate(tags) if t != 'fish'))
    trail, illegal = [], 0
    while game.live:
        o = game.observe()
        i = o.position
        if tags[i] == 'fish':
            action = fish.act(o, game)
        else:
            policy, model = seats[i]
            fb = policy.fallback
            fb.profiles = {j: measured[kind[j]] for j in range(6) if j != i}
            fb.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
            model.bind({j: tags[j] for j in range(6) if j != i})
            action, _ = hero_act_v5fast(policy, game, o)
            if tags[i] == 'hero':
                trail.append((o.street, action))
                illegal += not legal_in_game(game, o, action)
        game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
        game.act(action, checked=False)
    return game.payoffs[hero] / BIG_BLIND, trail, illegal


def lineup(field, seed):
    hero, others, stacks = deal(field, seed)
    tags = ['v9' if t == 'reg' else t for t in others[:hero]] + ['hero'] + \
           ['v9' if t == 'reg' else t for t in others[hero:]]
    return hero, tags, stacks[:hero] + [REG_BB] + stacks[hero:]


def est(vals, scale=100):
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1) if n > 1 else 0.
    se = sqrt(var / n)
    return dict(bb100=round(scale * m, 2), ci95=[round(scale * (m - 1.96 * se), 2), round(scale * (m + 1.96 * se), 2)],
                se=round(scale * se, 3), n=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--book', type=Path, required=True)
    ap.add_argument('--large-open-table', type=Path, required=True)
    ap.add_argument('--measured-profiles', type=Path, required=True)
    ap.add_argument('--deals', type=int, default=1024, help='deals per field')
    ap.add_argument('--seed', type=int, required=True, help='first seed; field k uses seed + k*10_000_000')
    ap.add_argument('--fields', nargs='+', default=list(FIELDS))
    ap.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    ap.add_argument('--fish', choices=list(FISH_MODELS), default='sticky',
                    help='fish model (limp_shy: sensitivity check, fewer raises behind limps)')
    ap.add_argument('--verify', type=int, default=16, help='deals per field fully replayed by every arm')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    t0 = perf_counter()
    saved = json.loads(args.cache.read_text())['policy']
    measured = {k: tuple(v) for k, v in json.loads(args.measured_profiles.read_text()).items()}
    table = LargeOpenTable.load(args.large_open_table)
    book = RangeProfileBook.load(args.book)
    base = build_v9(saved, table, book, floors={})
    pure = build_v9(saved, table, book)
    heroes = {a: build_v9(saved, table, book, floors=ARMS[a]) for a in args.arms}
    regs = [build_v9(saved, table, book) for _ in range(3)]
    fish = FISH_MODELS[args.fish](seed=7)
    detector = no_limp_layer(base[0])
    report = dict(args={k: str(v) for k, v in vars(args).items()}, arms={a: ARMS[a] for a in args.arms},
                  hashes=dict(cache=file_sha256(args.cache), book=file_sha256(args.book),
                              table=file_sha256(args.large_open_table), measured=file_sha256(args.measured_profiles)),
                  fields={})
    print('built in %.0fs' % (perf_counter() - t0), flush=True)
    for f_idx, field in enumerate(args.fields):
        tf = perf_counter()
        rows, illegal, mismatches = [], 0, 0
        overrides = Counter()
        for k in range(args.deals):
            s = args.seed + f_idx * 10_000_000 + k
            h, tags, st = lineup(field, s)
            seen = detector.limps_seen
            b, btrail, bad = play(base, regs, fish, s, h, tags, st, measured)
            illegal += bad
            fired = detector.limps_seen > seen
            row = [s, round(b, 2), int(fired)]
            vals = {}
            for a in args.arms:
                if fired or k < args.verify:
                    layer = no_limp_layer(heroes[a][0])
                    before = layer.overrides
                    v, trail, bad = play(heroes[a], regs, fish, s, h, tags, st, measured)
                    illegal += bad
                    overrides[a] += layer.overrides - before
                    if not fired and (v != b or trail != btrail):
                        mismatches += 1
                else:
                    v = b
                vals[a] = round(v, 2)
            if k < args.verify:
                v, trail, bad = play(pure, regs, fish, s, h, tags, st, measured)
                mismatches += v != b or trail != btrail
            row.append([vals[a] for a in args.arms])
            rows.append(row)
            if (k + 1) % 512 == 0:
                print(f'  {field} {k + 1}/{args.deals} {perf_counter() - tf:.0f}s', flush=True)
        if mismatches:
            raise RuntimeError(f'{field}: {mismatches} verification mismatches (skip shortcut invalid)')
        summary = {}
        for j, a in enumerate(args.arms):
            d = [r[3][j] - r[1] for r in rows]
            summary[a] = dict(delta=est(d), overrides=overrides[a],
                              capped50=est([max(-50, min(50, r[3][j])) - max(-50, min(50, r[1])) for r in rows]))
        report['fields'][field] = dict(rows=rows, base=est([r[1] for r in rows]), arms=summary,
                                       limp_deals=sum(r[2] for r in rows), illegal=illegal,
                                       verified=min(args.verify, args.deals), elapsed_s=round(perf_counter() - tf, 1))
        if illegal:
            raise RuntimeError(f'{field}: {illegal} illegal hero actions')
        print(f"{field}: base {report['fields'][field]['base']['bb100']:+.1f}, "
              f"limp deals {report['fields'][field]['limp_deals']}/{args.deals}", flush=True)
        for a, sm in summary.items():
            print(f"  {a:18} delta {sm['delta']['bb100']:+7.2f} {sm['delta']['ci95']}  "
                  f"capped {sm['capped50']['bb100']:+6.2f}  overrides {sm['overrides']}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report))
    report['elapsed_s'] = round(perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report))
    print('done in %.0fs' % report['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()

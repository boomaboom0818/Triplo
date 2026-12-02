"""Paired benchmark: exact Triplo v9 against v9 plus the opt-in fixes
``--guard-price-cap`` (pg) and ``--threebet-discipline`` (3b / 3bc).

Tables follow ``scripts/fish_field_benchmark.py`` (hero seat, fish stacks 30-113 BB,
hero and regulars 250 BB, deals by seed). Fish are ``StickyFish(seed=7)`` as in the
v9 confirmation. Regulars are either exact v9 copies (``--regs v9``, the default)
or the confirmation's styled mix (``--regs styled``: tight / wide / v7-fast).

The hero is v9 exactly as the live client builds it: v8-fast + frozen opponent
range book + recommended postflop guards + large-open defense at z=2, with the
leaderboard-fish flag taken from the seat tags.

Arms are ``v9`` (always first) and combinations joined with ``+`` of:

* ``pg<share>``: PressureGuard price cap, e.g. ``pg0.25``.
* ``3b``: ThreeBetDiscipline (light 3-bets only against fish openers).
* ``3bc<share>``: ``3b`` plus calling 4-bets with value 3-bets at price <= share.
* ``vc<share>``: only the value-continue rule (light 3-bets kept).
* ``nl``: NoLimp (learned first-in limps become opens; docs/NO-LIMP.md).
* ``3bv<chen>``: ``3b`` with value threshold Chen >= chen instead of 9 (chen <= 9 only:
  the shadow flag marks Chen < 9 light 3-bets, a superset of what it changes).

Speed-up (exact): v9 is played once per deal with transparent shadow layers that
record whether each fix *would* change a hero decision. When no component of an
arm would fire on v9's trajectory, the arm's trajectory is identical (every
policy is deterministic given the per-deal seeds), so its result is copied. Arms
are replayed in full only on deals where they fire. ``--verify N`` replays the
first N deals of each field for every arm without the shortcut and checks the
results are identical (and that the shadow layers do not change v9).

    python -m scripts.v9_fix_benchmark --cache runs/sim/playable-v64.json \\
        --deals 2048 --seed 2000000000 --arms v9 pg0.25 3b pg0.25+3b --out runs/sim/x.json
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.equity_policy import PressureGuard
from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.large_open import LargeOpenDefense, LargeOpenTable
from poker.opponent_ranges import ProfileRangeModel, RangeProfileBook, attach, file_sha256
from poker.postflop_guards import PostflopGuardPolicy, RECOMMENDED_GUARD_CONFIG
from poker.threebet_discipline import ThreeBetDiscipline
from poker.no_limp import NoLimp
from scripts.fish_field_benchmark import FIELDS, REG_BB, deal
from scripts.range_profile_benchmark import StickyFish, build_hero, build_regs, legal_in_game, lineup
from scripts.v6_field_benchmark import hero_act_v5fast

LIVE_WEIGHTS = {'fish5': .04, 'fish4_reg1': .48, 'fish3_reg2': .40, 'fish2_reg3': .08}
# Measured from 2,937 live v9 hands (2026-11-30..12-02): regulars among the opponents at
# the last table check before each hand (0 / 1 / 2 / 3+ regulars).
V9_LIVE_WEIGHTS = {'fish5': 0., 'fish4_reg1': .178, 'fish3_reg2': .447, 'fish2_reg3': .375}
SOURCES = ('poker/equity_policy.py', 'poker/threebet_discipline.py', 'poker/no_limp.py', 'poker/fish_preflop.py',
           'poker/large_open.py', 'poker/postflop_guards.py', 'poker/opponent_ranges.py',
           'poker/history_cfr.py', 'poker/fast_game.py', 'poker/nocode_model.py',
           'scripts/v9_fix_benchmark.py', 'scripts/range_profile_benchmark.py',
           'scripts/fish_field_benchmark.py', 'scripts/v6_field_benchmark.py')


def parse_arm(name):
    cfg = dict(price_cap=None, threebet=False, cont=None, value_chen=9.0, no_limp=False)
    if name == 'v9':
        return cfg
    for part in name.split('+'):
        if part.startswith('pg'):
            cfg['price_cap'] = float(part[2:])
        elif part.startswith('3bc'):
            cfg['threebet'], cfg['cont'] = True, float(part[3:])
        elif part.startswith('3bv'):
            cfg['threebet'], cfg['value_chen'] = True, float(part[3:])
        elif part.startswith('vc'):
            cfg['cont'] = float(part[2:])
        elif part == 'nl':
            cfg['no_limp'] = True
        elif part == '3b':
            cfg['threebet'] = True
        else:
            raise ValueError(f'unknown arm component {part!r}')
    return cfg


class ShadowGuard(PressureGuard):
    """v9's guard; records the call price of every preflop fold veto."""

    def __init__(self, version):
        super().__init__(version)
        self.veto_prices = []

    def act(self, o, proposed, fallback=None):
        guarded = super().act(o, proposed, fallback)
        if guarded == 'fold' and proposed != 'fold' and not o.street:
            self.veto_prices.append(o.call / max(1, o.pot + o.call))
        return guarded


class ShadowThreeBet(ThreeBetDiscipline):
    """Returns the inner action; records whether 3b / 3bc(price) would change it."""

    def __init__(self, inner):
        super().__init__(inner, continue_value=True, continue_price=1.0)
        object.__setattr__(self, 'light', False)
        object.__setattr__(self, 'cont_prices', [])

    _OWN = ThreeBetDiscipline._OWN + ('light', 'cont_prices')

    def act(self, o, **kwargs):
        action = self.inner.act(o, **kwargs)
        if self.light_threebet_replacement(o, action) is not None:
            object.__setattr__(self, 'light', True)
        elif self.value_continue(o, action) is not None:
            self.cont_prices.append(o.call / max(1, o.pot + o.call))
        return action

    def reset(self):
        object.__setattr__(self, 'light', False)
        object.__setattr__(self, 'cont_prices', [])


def core_of(policy):
    seen = set()
    while hasattr(policy, 'inner') and id(policy) not in seen:
        seen.add(id(policy))
        policy = policy.inner
    return policy


def build_v9(saved, book, table, cfg=None, shadow=False):
    """The live v9 stack (client wrapper order) with an optional fix configuration."""
    cfg = cfg or parse_arm('v9')
    fish = build_hero(saved)                       # FishPreflop(HistoryPolicy, steal=False), v8-fast fallback
    core = core_of(fish)
    if shadow:
        core.pressure_guard = ShadowGuard(core.pressure_guard.version)
    elif cfg['price_cap'] is not None:
        core.pressure_guard.price_cap = cfg['price_cap']
    if shadow:
        object.__setattr__(fish, 'inner', NoLimp(core, floors={}))   # detect only: never changes an action
    elif cfg.get('no_limp'):
        object.__setattr__(fish, 'inner', NoLimp(core))
    layer = fish
    if shadow:
        layer = ShadowThreeBet(layer)
    elif cfg['threebet'] or cfg['cont'] is not None:
        layer = ThreeBetDiscipline(layer, value_chen=cfg['value_chen'], restrict_light=cfg['threebet'],
                                   continue_value=cfg['cont'] is not None,
                                   continue_price=cfg['cont'] or .40)
    layer = PostflopGuardPolicy(layer, config=RECOMMENDED_GUARD_CONFIG)
    layer = LargeOpenDefense(layer, table, z=2.0)
    model = ProfileRangeModel(book.profile_for, book.shrink)
    attach(layer.fallback, model)
    return layer, model


def find_layer(policy, kind):
    seen = set()
    while policy is not None and id(policy) not in seen:
        if isinstance(policy, kind):
            return policy
        seen.add(id(policy))
        policy = getattr(policy, 'inner', None)
    return None


def play(seats, models, fish, seed, hero, tags, stacks, measured):
    """seats/models: position -> policy/range model for every non-fish seat."""
    kind = {i: 'fish' if t == 'fish' else 'reg' for i, t in enumerate(tags)}
    for i, t in enumerate(tags):
        if t != 'fish':
            seats[i].rng.seed(f'fish-bench:{seed}:{i}')
    game = FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in stacks],
                    lean=sum(1 << i for i, t in enumerate(tags) if t != 'fish'))
    trail, illegal = [], 0
    while game.live:
        o = game.observe()
        i = o.position
        t = tags[i]
        if t == 'fish':
            action = fish.act(o, game)
        else:
            seat = seats[i]
            action = seat.override(o, game) if hasattr(seat, 'override') else None
            if action is None:
                fb = seat.fallback
                fb.profiles = {j: measured[kind[j]] for j in range(6) if j != i}
                fb.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
                if models.get(i) is not None:
                    models[i].bind({j: tags[j] for j in range(6) if j != i})
                action, _ = hero_act_v5fast(seat, game, o)
            if t == 'hero':
                trail.append((o.street, action))
                illegal += not legal_in_game(game, o, action)
        game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
        game.act(action, checked=False)
    return game.payoffs[hero] / BIG_BLIND, trail, illegal


def fires(cfg, guard_prices, light, cont_prices, limped=False):
    if cfg.get('no_limp') and limped:
        return True
    if cfg['price_cap'] is not None and any(p < cfg['price_cap'] for p in guard_prices):
        return True
    if cfg['value_chen'] > 9:
        raise ValueError('value_chen above 9 is not covered by the shadow flag')
    if cfg['threebet'] and light:
        return True
    return cfg['cont'] is not None and any(p <= cfg['cont'] for p in cont_prices)


def est(vals):
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / max(1, n - 1)
    se = sqrt(var / n)
    return dict(bb100=round(100 * m, 2), ci95=[round(100 * (m - 1.96 * se), 2), round(100 * (m + 1.96 * se), 2)],
                se100=round(100 * se, 3), n=n)


def weighted(per_field, weights):
    """Combine per-field mean/se (independent fields) with fixed weights."""
    fields = [f for f in weights if f in per_field]
    total = sum(weights[f] for f in fields)
    m = sum(weights[f] / total * per_field[f]['bb100'] for f in fields)
    se = sqrt(sum((weights[f] / total * per_field[f]['se100']) ** 2 for f in fields))
    return dict(bb100=round(m, 2), ci95=[round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)], se100=round(se, 3),
                weights={f: round(weights[f] / total, 4) for f in fields})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--book', type=Path, default=REPO / 'artifacts/opponent-ranges/book-sim.json')
    ap.add_argument('--large-open-table', type=Path, default=REPO / 'artifacts/large-open/table-train-001.json')
    ap.add_argument('--measured-profiles', type=Path, required=True)
    ap.add_argument('--deals', type=int, default=1024)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fields', nargs='+', default=list(FIELDS))
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--regs', choices=('v9', 'styled'), default='v9')
    ap.add_argument('--verify', type=int, default=8, help='deals per field replayed in full for every arm')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.arms[0] != 'v9':
        ap.error('first arm must be v9')
    cfgs = {a: parse_arm(a) for a in args.arms}
    t0 = perf_counter()
    saved = json.loads(args.cache.read_text())['policy']
    measured = {k: tuple(v) for k, v in json.loads(args.measured_profiles.read_text()).items()}
    book = RangeProfileBook.load(args.book)
    table = LargeOpenTable.load(args.large_open_table)
    fish = StickyFish(seed=7)
    shadow, shadow_model = build_v9(saved, book, table, shadow=True)
    plain, plain_model = build_v9(saved, book, table)
    arms = {a: build_v9(saved, book, table, cfgs[a]) for a in args.arms[1:]}
    if args.regs == 'v9':
        reg_pool = [build_v9(saved, book, table) for _ in range(3)]
    else:
        styled = build_regs(saved)
    sg = core_of(shadow).pressure_guard
    s3 = find_layer(shadow, ShadowThreeBet)
    snl = find_layer(shadow, NoLimp)

    def table_for(field, s):
        if args.regs == 'v9':
            h, others, st = deal(field, s)
            tags = others[:h] + ['hero'] + others[h:]
            stacks = st[:h] + [REG_BB] + st[h:]
            tags = ['v9' if t == 'reg' else t for t in tags]
            return h, tags, stacks
        return lineup(field, s)

    def seat_map(hero_pol, hero_model, h, tags):
        seats, models, used = {h: hero_pol}, {h: hero_model}, Counter()
        for i, t in enumerate(tags):
            if t in ('fish', 'hero'):
                continue
            if args.regs == 'v9':
                seats[i], models[i] = reg_pool[used['v9']]
            else:
                seats[i], models[i] = styled[t][used[t]], None
            used[t] += 1
        return seats, models

    report = dict(args={k: str(v) for k, v in vars(args).items()}, configs=cfgs,
                  cache_sha256=file_sha256(args.cache), book_sha256=file_sha256(args.book),
                  large_open_table_sha256=file_sha256(args.large_open_table),
                  measured_profiles_sha256=file_sha256(args.measured_profiles),
                  sources={p: file_sha256(REPO / p) for p in SOURCES}, measured=measured, fields={})
    for f_idx, field in enumerate(args.fields):
        rows, tf = [], perf_counter()
        verify_ok, verified = True, 0
        for k in range(args.deals):
            s = args.seed + f_idx * 1_000_000 + k
            h, tags, stacks = table_for(field, s)
            sg.veto_prices.clear()
            s3.reset()
            limps_before = snl.limps_seen
            base, trail, bad = play(*seat_map(shadow, shadow_model, h, tags), fish, s, h, tags, stacks, measured)
            prices, light, cont = list(sg.veto_prices), s3.light, list(s3.cont_prices)
            limped = snl.limps_seen > limps_before
            row = dict(seed=s, tags=''.join(t[0] for t in tags), v9=base, illegal=bad, played={}, changed={},
                       guard_vetoes=[round(p, 3) for p in prices], light=light, limped=limped,
                       cont=[round(p, 3) for p in cont])
            for a in args.arms[1:]:
                if fires(cfgs[a], prices, light, cont, limped):
                    pay, tr, bad = play(*seat_map(*arms[a], h, tags), fish, s, h, tags, stacks, measured)
                    row[a], row['played'][a], row['changed'][a] = pay, True, tr != trail
                    row['illegal'] += bad
                else:
                    row[a], row['played'][a], row['changed'][a] = base, False, False
            if k < args.verify:
                again, tr, _ = play(*seat_map(plain, plain_model, h, tags), fish, s, h, tags, stacks, measured)
                verify_ok &= again == base and tr == trail
                for a in args.arms[1:]:
                    full, _, _ = play(*seat_map(*arms[a], h, tags), fish, s, h, tags, stacks, measured)
                    verify_ok &= full == row[a]
                verified += 1
            rows.append(row)
            if (k + 1) % 256 == 0:
                print(f'  {field} {k + 1}/{args.deals} {perf_counter() - tf:.0f}s', flush=True)
        out = dict(rows=rows, verify_identical=verify_ok, verified_deals=verified,
                   illegal=sum(r['illegal'] for r in rows), elapsed_s=round(perf_counter() - tf, 1),
                   base=est([r['v9'] for r in rows]), arms={})
        for a in args.arms[1:]:
            d = [r[a] - r['v9'] for r in rows]
            cap = [max(-50, min(50, r[a])) - max(-50, min(50, r['v9'])) for r in rows]
            out['arms'][a] = dict(abs=est([r[a] for r in rows]), delta=est(d), delta_capped50=est(cap),
                                  played=sum(r['played'][a] for r in rows),
                                  changed=sum(r['changed'][a] for r in rows))
            sm = out['arms'][a]
            print(f"  {field:11} {a:14} delta {sm['delta']['bb100']:+7.2f} {sm['delta']['ci95']} "
                  f"capped {sm['delta_capped50']['bb100']:+6.2f} changed {sm['changed']}", flush=True)
        print(f'  {field} verify_identical={verify_ok} ({verified} deals) illegal={out["illegal"]}', flush=True)
        report['fields'][field] = out
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report))
    report['live_weighted'] = {a: weighted({f: report['fields'][f]['arms'][a]['delta'] for f in report['fields']},
                                           LIVE_WEIGHTS) for a in args.arms[1:]}
    report['elapsed_s'] = round(perf_counter() - t0, 1)
    digest = sha256(json.dumps([[r[a] for a in args.arms] for f in report['fields'].values()
                                for r in f['rows']]).encode()).hexdigest()
    report['returns_sha256'] = digest
    args.out.write_text(json.dumps(report))
    print(json.dumps(dict(live_weighted=report['live_weighted'], returns_sha256=digest,
                          elapsed_s=report['elapsed_s']), indent=1), flush=True)


if __name__ == '__main__':
    main()

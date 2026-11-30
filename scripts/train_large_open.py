"""Train the large-open defense table (poker/large_open.py): portable, bounded, one process.

Monte Carlo regret matching at hero's first preflop decision facing one 3 / 3.5 / 4 BB
open, with v8-fast's real continuation. Each training hand:

1. A table is dealt as in scripts/fish_field_benchmark.py, with each regular seat a
   TRAIN_FAMILIES large opener with probability ``--reg-mix`` (else a v7-fast copy) and
   fish played by ``StickyFish(seed=101)`` (the benchmark uses seed 7: different draws).
2. Seats act until hero's turn. If it is a large-open spot without a usable learned row
   (exactly where the adapter may act), hero's hole cards are re-dealt ``--hands`` times
   from the cards no one can see (deck positions 20+, so the board and every opponent's
   cards are unchanged and the opens before hero, which cannot depend on hero's cards,
   stay valid), stratified toward thin (context, hand bucket) cells.
3. For each hand every abstract action (fold, call, raise) and v8-fast's own action
   (``base``) is played to the end with identical RNG state (common random numbers):
   v8-fast plays every later hero decision (4-bet defense, whole postflop), so values
   are those of the continuation that runs live.
4. Per cell: n, per-action sum, paired differences against ``base`` (sum and sum of
   squares, for the adapter's confidence gate), and regret-matching+ regrets / linear
   average strategy (reported for reference).

Nothing is forked and no POSIX-only module is used. Stops at ``--max-spots`` or
``--time-budget`` seconds, saves the table every ``--save-every`` spots, and resumes
from an existing table (continuing its seed stream).

    python scripts/train_large_open.py --out runs/large-open/train-001 --time-budget 1800
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from poker.fast_eval import NAMES
from poker.fast_game import BIG_BLIND
from poker.large_open import ACTIONS, SCHEMA, hand_bucket, learned_row_usable, parse_spot, to_legal
from poker.large_open_opponents import TRAIN_FAMILIES, StickyFish
from scripts import large_open_sim as S

TRAIN_SEED = 3_000_000_000
FIELD_WEIGHTS = {'fish5': .10, 'fish4_reg1': .30, 'fish3_reg2': .35, 'fish2_reg3': .25}
SOURCES = ('poker/large_open.py', 'poker/large_open_opponents.py', 'scripts/large_open_sim.py',
           'scripts/train_large_open.py', 'poker/fish_preflop.py', 'poker/nocode_model.py',
           'poker/equity_pricing.py', 'poker/equity_policy.py', 'poker/river_solver_fallback.py',
           'poker/history_cfr.py')


def new_cell():
    k = len(ACTIONS)
    return dict(n=0, sum=[0.] * k, dsum=[0.] * k, dsq=[0.] * k, regret=[0.] * k, avg=[0.] * k,
                base=Counter())


def update(cell, values, base_value, base_choice):
    """values: per-ACTIONS payoffs (BB) for one sample; base_value: v8's action payoff."""
    cell['n'] += 1
    t = cell['n']
    k = len(ACTIONS)
    pos = [max(r, 0.) for r in cell['regret']]
    total = sum(pos)
    sigma = [p / total for p in pos] if total else [1 / k] * k
    ev = sum(s * v for s, v in zip(sigma, values))
    for i in range(k):
        cell['sum'][i] += values[i]
        d = values[i] - base_value
        cell['dsum'][i] += d
        cell['dsq'][i] += d * d
        cell['regret'][i] = max(0., cell['regret'][i] + values[i] - ev)   # regret matching+
        cell['avg'][i] += t * sigma[i]                                    # linear averaging
    cell['base'][base_choice] += 1


def swap_hole(game, pos, cards):
    """Clone of ``game`` with ``pos``'s hole cards swapped for ``cards`` from the unseen deck."""
    g = game.clone()
    n = g.n
    deck = list(g.deck)
    for slot, card in zip((pos, n + pos), cards):
        j = deck.index(card)
        if j < 2 * n + 8 and j not in (pos, n + pos):
            raise ValueError('replacement card is dealt or on the board')
        deck[slot], deck[j] = deck[j], deck[slot]
    g.deck = deck
    hole = list(g.hole)
    hole[pos] = (deck[pos], deck[n + pos])
    g.hole = hole
    return g


def finish(game, seats, tags, profiles, hero, forced):
    """Play out from hero's decision with ``forced`` as hero's action; hero payoff in BB."""
    o = game.observe()
    S.apply(game, o, forced)
    while game.live:
        o = game.observe()
        S.apply(game, o, S.decide(seats, tags, game, o, profiles))
    return game.payoffs[hero] / BIG_BLIND


def run(args):
    saved, cache_meta = S.load_saved(args.cache)
    profiles = S.measured_profiles(saved)
    hero_pol = S.build_v8(saved)
    seats_pool = S.Seats(saved, StickyFish(seed=101))
    out = args.out
    table_path = out / 'table.json'
    if table_path.exists():
        doc = json.loads(table_path.read_text())
        cells = {c: {b: dict(v, base=Counter(v['base'])) for b, v in bs.items()} for c, bs in doc['cells'].items()}
        stats = Counter(doc['stats'])
        it = doc['next_iteration']
    else:
        cells, stats, it = {}, Counter(), 0
    log = open(out / 'samples.jsonl', 'a')
    t0 = perf_counter()
    spots_now = 0

    def save():
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        doc = dict(schema=SCHEMA, actions=list(ACTIONS), trainer='mc-regret-matching-plus-v1',
                   config=cfg, cache=cache_meta, profiles=profiles, train_families=TRAIN_FAMILIES,
                   train_seed=TRAIN_SEED, next_iteration=it, stats=dict(stats),
                   sources=S.file_sha(*[REPO / p for p in SOURCES]),
                   cells={c: {b: dict(v, base=dict(v['base'])) for b, v in sorted(bs.items())}
                          for c, bs in sorted(cells.items())})
        S.dump_json(table_path, doc)

    fields, weights = zip(*FIELD_WEIGHTS.items())
    while spots_now < args.max_spots and perf_counter() - t0 < args.time_budget:
        seed = TRAIN_SEED + it
        it += 1
        rng = Random(f'large-open-train:{seed}')
        field = rng.choices(fields, weights)[0]
        hero, tags, stacks = S.lineup(field, seed, args.reg_mix, TRAIN_FAMILIES)
        seats = seats_pool.assign(tags, hero_pol)
        S.reseed(seats, tags, f'train:{seed}')
        game = S.new_game(seed, tags, stacks)
        stats['hands'] += 1
        while game.live and game.actors[0] != hero:
            o = game.observe()
            S.apply(game, o, S.decide(seats, tags, game, o, profiles))
        if not game.live:
            continue
        o = game.observe()
        spot = parse_spot(o, lambda j: tags[j] == 'fish')
        if spot is None:
            continue
        stats['spots'] += 1
        hero_pol.fallback.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
        if learned_row_usable(hero_pol.inner, o):
            stats['learned_row'] += 1
            continue
        spots_now += 1
        ctx = spot.key(True)
        stats['ctx:' + ctx] += 1
        opener_tag = tags[spot.opener_pos]
        # Hero hands: own cards plus every combo of the unseen cards (deck positions 20+).
        n = game.n
        unseen = game.deck[2 * n + 8:] + [game.hole[hero][0], game.hole[hero][1]]
        by_bucket = {}
        for a, b in combinations(unseen, 2):
            by_bucket.setdefault(hand_bucket((NAMES[a], NAMES[b])), []).append((a, b))
        bucket_names = sorted(by_bucket)
        cell_map = cells.setdefault(ctx, {})
        for k in range(args.hands):
            w = [1 / (1 + cell_map.get(b, {'n': 0})['n']) ** .5 for b in bucket_names]
            bucket = rng.choices(bucket_names, w)[0]
            cards = rng.choice(by_bucket[bucket])
            g = swap_hole(game, hero, cards)
            label = f'branch:{seed}:{k}'
            S.reseed(seats, tags, label)
            o2 = g.observe()
            base_action = S.decide(seats, tags, g, o2, profiles)
            concrete = {}
            for name in ACTIONS:
                concrete[name] = to_legal(o2, spot, name)
            payoff = {}
            for act in set(concrete.values()) | {base_action}:
                S.reseed(seats, tags, label)
                payoff[act] = finish(g.clone(), seats, tags, profiles, hero, act)
            values = [payoff[concrete[name]] for name in ACTIONS]
            base_choice = next((nm for nm in ACTIONS if concrete[nm] == base_action), 'other')
            update(cell_map.setdefault(bucket, new_cell()), values, payoff[base_action], base_choice)
            stats['samples'] += 1
            log.write(json.dumps([seed, k, field, ctx, opener_tag, bucket, ''.join(NAMES[c] for c in cards),
                                  base_choice, [round(v, 2) for v in values], round(payoff[base_action], 2)]) + '\n')
        if spots_now % args.save_every == 0:
            log.flush()
            save()
            el = perf_counter() - t0
            print(f'{spots_now} spots, {stats["samples"]} samples, {stats["hands"]} hands, {el:.0f}s', flush=True)
    log.close()
    save()
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=None)
    ap.add_argument('--max-spots', type=int, default=10 ** 9)
    ap.add_argument('--time-budget', type=float, default=1800)
    ap.add_argument('--hands', type=int, default=4, help='hero hands re-dealt per spot')
    ap.add_argument('--reg-mix', type=float, default=.6)
    ap.add_argument('--save-every', type=int, default=200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = run(args)
    print(json.dumps(dict(stats), indent=1))


if __name__ == '__main__':
    main()

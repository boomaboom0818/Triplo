"""Portable, bounded-memory paired benchmark vs EXACT Triplo v8-fast.

Reproduces ``scripts/fish_field_benchmark.py``'s exact ``v8_fast`` baseline
configuration (250 BB hero, ``learned_postflop=False``, ``min_visits=64``,
``stack_press=True``, ``deep_value=True``, ``solve_river=True``,
``defend_3bet=True``, ``flop_peel=True``, ``turn_defend=True``,
``FishPreflop(steal=False)``, ``fish_size={1:.75,2:1,3:1.25}``,
``fish_raise=('top',.6)``) without requiring Linux ``/tmp`` caches or ``fork``.

Supports sticky ``no_code`` fish tables AND realistic aggressive/tight regular
tables, and saves full reproducible raw paired returns, hashes, exact baseline
config, 95% confidence intervals, big-pot metrics, and action-change deltas.

Example:
    python scripts/postflop_guard_benchmark.py \\
        --checkpoint runs/base-guard-preflop-v64.json \\
        --deals 1024 --fields fish5 fish4_reg1 fish2_reg3 reg5 agg_tight_mix stab5 \\
        --arms v8_fast h1_board_fish_air h2_river_raise_1p h2_river_raise_capped h3_extreme_ob \\
        --out runs/screen-1024.json
"""
import argparse
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
import subprocess
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from poker.fast_game import BIG_BLIND, FastGame
from poker.fish_preflop import FishPreflop
from poker.nocode_model import NoCodeFish
from poker.opponent_stats import OpponentStats
from poker.postflop_guards import PostflopGuardConfig, PostflopGuardPolicy, RECOMMENDED_GUARD_CONFIG
from scripts.fish_field_benchmark import (
    EXTRA_ARMS,
    FISH_STACKS,
    REG_BB,
    deal as fish_deal,
)
from scripts.v6_field_benchmark import (
    ARM_PRESETS,
    HudExploiter,
    ScriptedOpponent,
    StabExploiter,
    build_policy,
    hero_act_v5fast,
)

# Exact v8_fast configuration mirrored from scripts/fish_field_benchmark.py
EXACT_V8_FAST_CONFIG = {
    'hero_bb': REG_BB,
    'min_visits': 64,
    'learned_postflop': False,
    'fallback': 'equity-guarded-v5',
    'stack_press': True,
    'deep_value': True,
    'solve_river': True,
    'defend_3bet': True,
    'flop_peel': True,
    'turn_defend': True,
    'fish_size': {1: 0.75, 2: 1.0, 3: 1.25},
    'fish_raise': ['top', 0.6],
    'fish_preflop': {'steal': False},
}

FIELDS = {
    # Exact fish_field_benchmark lineups
    'fish5': ('fish',) * 5,
    'fish4_reg1': ('fish',) * 4 + ('reg',),
    'fish3_reg2': ('fish',) * 3 + ('reg',) * 2,
    'fish2_reg3': ('fish',) * 2 + ('reg',) * 3,
    # Realistic aggressive & tight regular fields (250 BB deep)
    'reg5': ('reg',) * 5,
    'agg_tight_mix': ('tight', 'pressure', 'hud_exploiter', 'stab_exploiter', 'reg'),
    'stab5': ('stab_exploiter',) * 5,
    'pressure5': ('pressure',) * 5,
}

GUARD_ARMS = {
    'v8_fast': PostflopGuardConfig(),
    'g_default_off': PostflopGuardConfig(),  # sanity check: identical to v8_fast
    'h1_board_only': PostflopGuardConfig(river_board_plays_guard=True),
    'h1_fish_air': PostflopGuardConfig(river_board_plays_guard=True, river_solver_fish_nobluff='air'),
    'h1_fish_nontp': PostflopGuardConfig(river_board_plays_guard=True, river_solver_fish_nobluff='non_tp'),
    'h1_fish_air_noinf': PostflopGuardConfig(
        river_board_plays_guard=True, river_solver_fish_nobluff='air', river_solver_no_fish_inflate=True,
    ),
    'h1_no_air_call': PostflopGuardConfig(river_solver_no_air_call=True),
    'h2_rr_1p': PostflopGuardConfig(river_raise_guard='one_pair'),
    'h2_rr_1p_fish': PostflopGuardConfig(river_raise_guard='one_pair_fish'),
    'h2_rr_capped': PostflopGuardConfig(river_raise_guard='capped'),
    'h3_extreme_ob': PostflopGuardConfig(extreme_overbet_guard=True),
    'h4_river_probe': PostflopGuardConfig(river_probe_defend=True),
    'h5_mw_fish_raise': PostflopGuardConfig(multiway_fish_raise_guard=True),
    'combo_h123': PostflopGuardConfig(
        river_board_plays_guard=True,
        river_solver_fish_nobluff='air',
        river_raise_guard='one_pair',
        extreme_overbet_guard=True,
    ),
    'combo_h123_capped': PostflopGuardConfig(
        river_board_plays_guard=True,
        river_solver_fish_nobluff='air',
        river_raise_guard='capped',
        extreme_overbet_guard=True,
    ),
    'combo_h123_nontp': PostflopGuardConfig(
        river_board_plays_guard=True,
        river_solver_fish_nobluff='non_tp',
        river_raise_guard='capped',
        extreme_overbet_guard=True,
    ),
    # Confirmation candidates (narrowed from 1024-deal screen)
    'c1_fish_rsolv': PostflopGuardConfig(
        river_solver_fish_nobluff='air',
        river_solver_no_fish_inflate=True,
    ),
    'c1_fish_rsolv_nontp': PostflopGuardConfig(
        river_solver_fish_nobluff='non_tp',
        river_solver_no_fish_inflate=True,
    ),
    'c2_no_air_call': PostflopGuardConfig(
        river_solver_no_air_call=True,
    ),
    'c3_extreme_ob': PostflopGuardConfig(
        extreme_overbet_guard=True,
    ),
    'c13_recommended': RECOMMENDED_GUARD_CONFIG,
    'c_bundle': PostflopGuardConfig(
        river_solver_fish_nobluff='air',
        river_solver_no_fish_inflate=True,
        river_solver_no_air_call=True,
        extreme_overbet_guard=True,
    ),
}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_rev():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    except Exception:
        return 'unknown'


def make_v8_fast_hero(saved, guard_cfg=None):
    """Build exact v8_fast hero policy, optionally wrapped with PostflopGuardPolicy."""
    cfg = EXTRA_ARMS['v8_fast']
    pol = build_policy(saved, cfg)
    pol = FishPreflop(pol, **cfg['preflop'])
    if guard_cfg is not None:
        pol = PostflopGuardPolicy(pol, config=guard_cfg)
    return pol


def deal_lineup(field, seed):
    if field in ('fish5', 'fish4_reg1', 'fish3_reg2', 'fish2_reg3'):
        return fish_deal(field, seed)
    rng = Random(f'guard-lineup:{field}:{seed}')
    hero = rng.randrange(6)
    others = list(FIELDS[field])
    rng.shuffle(others)
    stacks = [REG_BB for _ in others]
    return hero, others, stacks


def calibrate_all_profiles(saved, deals=300):
    """Fit OpponentStats (base, slope) offline for every opponent type in FIELDS."""
    stats = OpponentStats(min_faced=10)
    regs = [build_policy(saved, ARM_PRESETS['v7_fast']) for _ in range(6)]
    fish = NoCodeFish(seed=11)

    for f_idx, field in enumerate(('fish4_reg1', 'agg_tight_mix', 'reg5')):
        for i in range(deals):
            seed = 990_000 + f_idx * 100_000 + i
            hero, others, stacks = deal_lineup(field, seed)
            tags = others[:hero] + ['reg'] + others[hero:]
            st = stacks[:hero] + [REG_BB] + stacks[hero:]
            reg_iter = iter(regs)
            bots = {
                'tight': ScriptedOpponent('tight'),
                'pressure': ScriptedOpponent('pressure'),
                'hud_exploiter': HudExploiter(target_seat=hero),
                'stab_exploiter': StabExploiter(target_seat=hero),
            }
            seats = {}
            for pos, t in enumerate(tags):
                seats[pos] = next(reg_iter) if t == 'reg' else (fish if t == 'fish' else bots[t])
            for pos, t in enumerate(tags):
                if t == 'reg':
                    seats[pos].rng.seed(f'cal:{seed}:{pos}')
            game = FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in st],
                            lean=sum(1 << pos for pos, t in enumerate(tags) if t == 'reg'))
            while game.live:
                o = game.observe()
                pos = o.position
                t = tags[pos]
                if t == 'reg':
                    seats[pos].fallback.profiles = {}
                    seats[pos].fallback.fish_seats = {j for j in range(6) if tags[j] == 'fish'}
                    action, _ = hero_act_v5fast(seats[pos], game, o)
                elif t in ('fish', 'hud_exploiter', 'stab_exploiter'):
                    action = seats[pos].act(o, game)
                else:
                    action = seats[pos].act(o)
                if o.street >= 1 and o.call > 0:
                    stats.observe(t, o.street, 'raise' if isinstance(action, int) else action, o.call, o.pot - o.call)
                game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
                game.act(action, checked=False)

    profiles = {}
    for t in ('fish', 'reg', 'tight', 'pressure', 'hud_exploiter', 'stab_exploiter'):
        base, slope, _ = stats.fit(t)
        profiles[t] = (round(base, 4), round(slope, 4))
    return profiles


def play_hand(hero_policy, regs, fish, seed, hero, others, stacks, profiles):
    """Play one paired hand and return (net_bb, hero_actions, hud_counter, guard_hits)."""
    tags = others[:hero] + ['hero'] + others[hero:]
    st = stacks[:hero] + [REG_BB] + stacks[hero:]
    reg_iter = iter(regs)
    bots = {
        'tight': ScriptedOpponent('tight'),
        'pressure': ScriptedOpponent('pressure'),
        'hud_exploiter': HudExploiter(target_seat=hero),
        'stab_exploiter': StabExploiter(target_seat=hero),
    }
    seats = {}
    for pos, t in enumerate(tags):
        if t == 'hero':
            seats[pos] = hero_policy
        elif t == 'reg':
            seats[pos] = next(reg_iter)
        elif t == 'fish':
            seats[pos] = fish
        else:
            seats[pos] = bots[t]
    for pos, t in enumerate(tags):
        if t in ('hero', 'reg'):
            seats[pos].rng.seed(f'fish-bench:{seed}:{pos}')
    kind = {pos: ('reg' if t == 'hero' else t) for pos, t in enumerate(tags)}
    game = FastGame(seed, button=5, stacks=[s * BIG_BLIND for s in st],
                    lean=sum(1 << pos for pos, t in enumerate(tags) if t in ('hero', 'reg')))
    hud = Counter()
    hero_actions = []
    guard_hits = []
    fish_set = {j for j in range(6) if tags[j] == 'fish'}

    while game.live:
        o = game.observe()
        pos = o.position
        t = tags[pos]
        if t in ('hero', 'reg'):
            seats[pos].fallback.profiles = {} if profiles is None else {
                j: profiles[kind[j]] for j in range(6) if j != pos and kind[j] in profiles
            }
            seats[pos].fallback.fish_seats = fish_set
            action, _ = hero_act_v5fast(seats[pos], game, o)
            if t == 'hero':
                hero_actions.append((o.street, action))
                lg = getattr(hero_policy, 'last_guard', None)
                if lg is not None:
                    guard_hits.append(lg['tag'])
                if o.street >= 1 and o.call > 0 and 'fold' in o.legal:
                    hud[f'st{o.street}_face'] += 1
                    if action == 'fold':
                        hud[f'st{o.street}_fold'] += 1
        elif t in ('fish', 'hud_exploiter', 'stab_exploiter'):
            action = seats[pos].act(o, game)
        else:
            action = seats[pos].act(o)
        game.history.append((o.player, o.position, o.street, action, o.pot, o.call))
        game.act(action, checked=False)

    return game.payoffs[hero] / BIG_BLIND, hero_actions, hud, guard_hits


def summarize_returns(vals):
    n = len(vals)
    m = mean(vals) * 100.0 if n else 0.0
    se = (stdev(vals) * 100.0 / sqrt(n)) if n > 1 else 0.0
    big30 = [v for v in vals if abs(v) >= 30.0]
    big100 = [v for v in vals if abs(v) >= 100.0]
    wins100 = [v for v in vals if v >= 100.0]
    loss100 = [v for v in vals if v <= -100.0]
    return dict(
        n=n,
        net_bb=round(sum(vals), 2),
        bb100=round(m, 2),
        se_bb100=round(se, 2),
        ci95=[round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)],
        big_pots_ge30=dict(n=len(big30), net_bb=round(sum(big30), 2)),
        big_pots_ge100=dict(
            n=len(big100), net_bb=round(sum(big100), 2),
            wins_n=len(wins100), wins_bb=round(sum(wins100), 2),
            losses_n=len(loss100), losses_bb=round(sum(loss100), 2),
        ),
        worst_hand_bb=round(min(vals, default=0.0), 2),
        best_hand_bb=round(max(vals, default=0.0), 2),
    )


def summarize_delta(cand_vals, base_vals, changed_flags, guard_tag_counts):
    diffs = [a - b for a, b in zip(cand_vals, base_vals)]
    n = len(diffs)
    m = mean(diffs) * 100.0 if n else 0.0
    se = (stdev(diffs) * 100.0 / sqrt(n)) if n > 1 else 0.0
    changed_diffs = [d for d, ch in zip(diffs, changed_flags) if ch]
    big_diffs = [a - b for a, b in zip(cand_vals, base_vals) if abs(a) >= 30.0 or abs(b) >= 30.0]
    return dict(
        bb100=round(m, 2),
        se_bb100=round(se, 2),
        ci95=[round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)],
        net_delta_bb=round(sum(diffs), 2),
        changed_hands=len(changed_diffs),
        changed_net_delta_bb=round(sum(changed_diffs), 2),
        changed_avg_delta_bb=round(mean(changed_diffs), 2) if changed_diffs else 0.0,
        big_pot_delta_bb=round(sum(big_diffs), 2),
        guard_triggers=dict(guard_tag_counts),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True, help='Path to checkpoint or compact inference cache JSON')
    ap.add_argument('--source-checkpoint', type=Path, default=None, help='Optional original read-only checkpoint path to hash')
    ap.add_argument('--deals', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=620_000_000)
    ap.add_argument('--fields', nargs='+', default=['fish5', 'fish4_reg1', 'fish2_reg3', 'reg5', 'agg_tight_mix', 'stab5'])
    ap.add_argument('--arms', nargs='+', default=['v8_fast', 'h1_fish_air', 'h2_rr_1p', 'h2_rr_capped', 'h3_extreme_ob', 'combo_h123'])
    ap.add_argument('--profiles-cache', type=Path, default=Path('runs/guard-bench-profiles.json'))
    ap.add_argument('--save-raw', action='store_true', default=True, help='Save raw per-deal paired returns')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    if args.arms[0] != 'v8_fast':
        raise SystemExit('First arm must be v8_fast so every paired delta is against exact v8_fast.')
    for a in args.arms:
        if a not in GUARD_ARMS:
            raise SystemExit(f'Unknown arm: {a}. Available: {sorted(GUARD_ARMS)}')
    for f in args.fields:
        if f not in FIELDS:
            raise SystemExit(f'Unknown field: {f}. Available: {sorted(FIELDS)}')

    t0 = perf_counter()
    saved = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    if 'policy' in saved:
        saved = saved['policy']

    if args.profiles_cache.exists():
        profiles = {k: tuple(v) for k, v in json.loads(args.profiles_cache.read_text(encoding='utf-8')).items()}
    else:
        profiles = calibrate_all_profiles(saved, deals=300)
        args.profiles_cache.parent.mkdir(parents=True, exist_ok=True)
        args.profiles_cache.write_text(json.dumps(profiles, indent=2), encoding='utf-8')

    print('Calibrated profiles:', profiles, flush=True)
    hero_pols = {
        name: make_v8_fast_hero(saved, None if name == 'v8_fast' else GUARD_ARMS[name])
        for name in args.arms
    }
    regs = [build_policy(saved, ARM_PRESETS['v7_fast']) for _ in range(6)]
    fish = NoCodeFish(seed=7)

    results = {}
    raw_returns = {}
    for f_idx, field in enumerate(args.fields):
        t_f = perf_counter()
        first = args.seed + f_idx * 1_000_000
        per_arm = {name: [] for name in args.arms}
        per_arm_hud = {name: Counter() for name in args.arms}
        per_arm_changed = {name: [] for name in args.arms}
        per_arm_tags = {name: Counter() for name in args.arms}

        for seed in range(first, first + args.deals):
            hero, others, stacks = deal_lineup(field, seed)
            base_bb, base_acts, base_hud, _ = play_hand(hero_pols['v8_fast'], regs, fish, seed, hero, others, stacks, profiles)
            per_arm['v8_fast'].append(base_bb)
            per_arm_hud['v8_fast'].update(base_hud)
            per_arm_changed['v8_fast'].append(False)

            hero_postflop = any(st >= 1 for st, _ in base_acts)
            for name in args.arms[1:]:
                if not hero_postflop:
                    # Exact shortcut: PostflopGuardPolicy never modifies street==0 decisions.
                    per_arm[name].append(base_bb)
                    per_arm_hud[name].update(base_hud)
                    per_arm_changed[name].append(False)
                    continue
                bb, acts, hud, hits = play_hand(hero_pols[name], regs, fish, seed, hero, others, stacks, profiles)
                per_arm[name].append(bb)
                per_arm_hud[name].update(hud)
                per_arm_changed[name].append(acts != base_acts)
                per_arm_tags[name].update(hits)

        field_out = {}
        base_vals = per_arm['v8_fast']
        print(f'\n[{field}] ({args.deals} paired deals, {perf_counter() - t_f:.1f}s)', flush=True)
        for name in args.arms:
            vals = per_arm[name]
            abs_m = summarize_returns(vals)
            delta_m = None if name == 'v8_fast' else summarize_delta(
                vals, base_vals, per_arm_changed[name], per_arm_tags[name],
            )
            h = per_arm_hud[name]
            hud_m = {
                f'st{st}_fold_pct': round(100.0 * h[f'st{st}_fold'] / h[f'st{st}_face'], 1) if h[f'st{st}_face'] else None
                for st in (1, 2, 3)
            }
            field_out[name] = dict(abs=abs_m, delta=delta_m, hud_folds=hud_m)
            dstr = (
                f"delta={delta_m['bb100']:+6.1f} {delta_m['ci95']} chg={delta_m['changed_hands']:3d} "
                f"bigD={delta_m['big_pot_delta_bb']:+6.1f}"
                if delta_m else 'BASELINE'
            )
            print(
                f"  {name:18s}: abs={abs_m['bb100']:+7.1f} {abs_m['ci95']} | {dstr} | "
                f"F={hud_m['st1_fold_pct']} T={hud_m['st2_fold_pct']} R={hud_m['st3_fold_pct']}",
                flush=True,
            )
        results[field] = field_out
        if args.save_raw:
            raw_returns[field] = {
                name: [round(v, 3) for v in per_arm[name]]
                for name in args.arms
            }

    report = dict(
        schema='postflop-guard-benchmark-v1',
        git_rev=git_rev(),
        checkpoint_path=str(args.checkpoint),
        checkpoint_sha256=sha256_file(args.checkpoint),
        source_checkpoint_path=str(args.source_checkpoint) if args.source_checkpoint else None,
        source_checkpoint_sha256=sha256_file(args.source_checkpoint) if args.source_checkpoint else None,
        exact_baseline_config=EXACT_V8_FAST_CONFIG,
        arm_configs={name: GUARD_ARMS[name].to_dict() for name in args.arms},
        deals_per_field=args.deals,
        seed=args.seed,
        fields={f: list(FIELDS[f]) for f in args.fields},
        profiles=profiles,
        elapsed_s=round(perf_counter() - t0, 1),
        results=results,
        raw_paired_returns_bb=raw_returns if args.save_raw else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved report to {args.out} in {report["elapsed_s"]}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

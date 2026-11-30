# Learned defense against 3 / 3.5 / 4 BB opens

Status: **not promoted. No gain on fresh held-out deals.** The adapter, trainer and benchmark
work and stay in the tree, off by default. When it is off, it plays every hand exactly as v8-fast does.

## Problem

The checkpoint's lean menu only opens to 2-2.5 BB. Every open of 3 BB or more lands on compact
keys with zero visits, so v8-fast answers them with the tight-v1 preflop rules. When only fish
remain it uses FishPreflop's isolation rule instead. Live, it folds 71% (3 BB) to 92% (3.5-4 BB) of these
spots (origin/feat/triplo-v9 `docs/TRIPLO-V9.md`). That earlier work tried *size translation*,
which means reusing the learned 2.5 BB answers for bigger opens. Translation failed confirmation, and this is not
translation.

## What was built

| File | Role |
|---|---|
| `poker/large_open.py` | `parse_spot`, the abstraction, `LargeOpenTable` (gate), `LargeOpenDefense` (default-off wrapper) |
| `poker/large_open_opponents.py` | `StickyFish`, `LargeOpener` and the disjoint `TRAIN_FAMILIES` / `TEST_FAMILIES` |
| `scripts/build_preflop_cache.py` | streams the 842 MB checkpoint into a preflop-only inference cache (no `json.load`, portable) |
| `scripts/large_open_sim.py` | shared table simulation (identical to `fish_field_benchmark.play` for v8-fast) |
| `scripts/train_large_open.py` | portable, bounded, single-process trainer (no fork/resource/fcntl), resumable |
| `scripts/large_open_benchmark.py` | paired benchmark with raw per-deal JSONL, hashes, identity check, per-spot breakdown |
| `scripts/large_open_report.py` | table coverage and what the gate changes |
| `tests/test_large_open.py` | 18 tests (spots, legality, gate, hook, families, trainer, cache streaming, identities) |

**Spot.** This is hero's first preflop decision, facing exactly one raise to 6, 7 or 8 chips
(3 / 3.5 / 4 BB). The raise must be first-in, with only folds or calls after it, nobody all in, and at least
20 BB effective behind the open. The adapter only acts where the checkpoint has no usable
learned row, so it never overrides learned play.

**Abstraction.**

- Context: `size|seat|opener|mw`.
  - seat is `sb`, `bb` or `ip`.
  - opener is `fish_iso` (the FishPreflop spot), `fish` (a regular is still live) or `reg`. Fish status is the leaderboard flag, `fallback.is_fish`.
  - mw is 1 if anyone cold-called before hero.
- Hand: pair / suited / offsuit × 12 Chen-percentile buckets.
- Actions: fold, call, or a 3-bet to the legal size nearest 3× the open in position, 3.6× out of position, plus one open per caller.
  Every action is a member of `o.legal`.

**Training (actual 3, 3.5 and 4 BB contexts, compatible continuation).** This is Monte Carlo regret
matching (RM+) at the hero node. Each training hand works like this:

1. Deal a fish-field table. Each regular seat is a training-family large opener with
   probability 0.6, otherwise a v7-fast copy. Fish are `StickyFish(seed=101)`.
2. Play until it is hero's turn.
3. If it is a spot, re-deal hero's hole cards 4 times from the unseen cards (deck positions 20+).
   This leaves the board, every opponent's cards and the opens before hero unchanged.
4. Play each of fold, call, 3-bet and v8's own action to the end of the hand with identical RNG state.

**v8-fast plays every later hero decision**, including its 4-bet defense and its whole postflop engine
(`learned_postflop` off, river solver, fish exploits). So the values are a best response to the
continuation that actually runs live, not to some other postflop. The value-sized opener tell is
in the training population: `svan` opens 4 BB with 75% of its top 20% versus 15% of the rest.

The table stores, per cell, n, the per-action payoff sums, and paired differences against v8's action
(sum and sum of squares). It also keeps RM+ regrets and a linear-average strategy for reference. The gate
deviates from v8 only when the best action's paired advantage is more than z standard errors.

Run `train-001` lasted 2,400 s on one process at about 1.1 GB. It played 104,962 hands and found 19,411 spots,
1,882 of which already had a learned row and were skipped. That left 70,116 scored hands across 27 contexts.
Table: `artifacts/large-open/table-train-001.json` (sha256 prefix 0ebb91ac40cfefa5).

In-sample, the z=1 gate changes 5-18 of 28 buckets in most contexts, for +0.8 to +5.8 BB per spot.
**That is selection-biased training evidence.** The held-out runs below are what count.

## Evaluation

The baseline is exactly `fish_field_benchmark`'s `v8_fast` arm:

- current checkpoint, hero 250 BB
- stack_press and deep_value on, learned_postflop off, river solver on
- defend_3bet, flop_peel and turn_defend on
- `fish_size={1:.75,2:1,3:1.25}`, `fish_raise=('top',.6)`, FishPreflop with `steal=False`

A test confirms that the sim reproduces `fish_field_benchmark.play` hand for hand. Deals, seats, stacks and
opponent RNG are paired across arms. Opponents:

- Fish are `StickyFish(seed=7)`, so their random draws differ from training's seed 101.
- Each regular seat is a v7-fast copy or, with probability 0.5, a **held-out** family the trainer never saw:
  - `fixed35_h`: wide 3.5 BB opener, HUD-style postflop
  - `svan_h`: 4 / 2.5 BB with a weaker tell
  - `three_h`: 3 BB, HUD postflop
  - `wide4`: wide 4 BB opener with no tell
  - `tight35`: tight 3.5 BB opener, no_code-style postflop

Seeds come from ranges disjoint from training (3.0e9) and from earlier v8 and v9 runs.

The checkpoint is the preflop-only cache built from source sha256 `d553036c…a9d7674`. This is
decision-identical for every `learned_postflop=False` build, because `HistoryPolicy` only looks up
street-0 rows there. Each run's `summary.json` records the table, cache and source hashes.

Results are BB/100 differences against v8-fast with 95% intervals, weighted by the live table mix
(5 fish 4%, 4+1 48%, 3+2 40%, 2+3 8%):

| Run (seeds, deals per table type) | Arm | Uncapped | ±50 BB cap | Hands changed |
|---|---|---|---|---|
| Screen 1 (3.10e9, 1,024) | `off` | 0.0 | 0.0 | **0 of 4,096** |
| | gated z=1 | +18.4 [-25.9, +62.8] | +0.2 [-15.8, +16.1] | 235 |
| | z=2 | +22.1 [-17.9, +62.1] | +5.0 [-4.1, +14.2] | 43 |
| | best mean, no gate | +24.3 [-36.9, +85.5] | -7.0 [-27.2, +13.3] | 391 |
| Validation (3.11e9, 8,192) | gated z=1 | -4.0 [-15.3, +7.3] | **-7.1 [-12.4, -1.9]** | 1,735 |
| | z=2 | +2.8 [-3.5, +9.0] | -0.1 [-2.7, +2.6] | 384 |
| | best mean | +4.0 [-11.5, +19.4] | **-7.4 [-14.7, -0.1]** | 2,952 |
| Confirmation (3.30e9, 4,096, fresh) | `off` | 0.0 | 0.0 | **0 of 16,384** |
| | z=2 | +2.0 [-5.7, +9.7] | +2.4 [-1.9, +6.7] | 194 |
| | z=2, only `3.5\|ip\|reg` + `3.5\|bb\|reg` | -3.3 [-8.5, +1.9] | -1.3 [-2.8, +0.3] | 62 |

What the runs say:

- **Trusting the table more costs money.** Without the gate, or with z=1, the adapter changes many decisions
  and is significantly negative in capped (small-pot) terms on validation.
- **The strict z=2 gate is about neutral.** It was +2.8 on validation and +2.0 on confirmation, with intervals spanning zero
  on both runs. Its changes are few: about 1% of hands and 7% of spots.
- **The best-looking contexts did not hold up.** On validation, z=2 limited to 3.5 BB regular opens looked good in position
  (+1.96 BB per spot [+0.24, +3.68]), and most of the gain came against the held-out tight 3.5 BB opener
  (+3.9 BB per spot). On fresh seeds the same contexts gave -2.0 BB per spot in position and -3.6
  against that opener. The validation gain was selection noise.
- **The size tell was respected.** Against 4 BB opens (`svan_h`, `wide4`) the adapter stayed close to v8 at
  z=2 (about 0 BB per spot), so it did not repeat translation's -430 BB/100 loss against value-sized 4 BB opens.
  It also did not find value in widening against `wide4`.
- **Why the training gains do not transfer.** The table is a best response to the training families'
  continuations, for example how a v7-fast copy plays postflop after opening 65% of hands. Against differently built openers,
  those per-bucket edges vanish. v8's mostly-fold play is not clearly worse in this simulation, and the live
  v9 report agrees: 3 BB spots are already profitable (+1.9 BB per hand, mostly against fish).

**Not promoted.** It does not meet the deploy bar (beat v8 on fresh deals with the interval above zero
and no capped loss). 70k samples over about 750 cells (about 90 per cell) is a pilot-scale table. More
training would tighten the in-sample estimates, but the validation-to-confirmation reversal points to opponent
dependence, not too few samples.

## Interfaces for combination

- `LargeOpenDefense(inner, table, enabled=True, mode='gated', z=2.0, min_n=30, contexts=None,
  only_unlearned=True, opener_class=None)` wraps the outermost hero policy, outside `FishPreflop`.
  Attributes are forwarded, so `stack_press.act` and the client's fallback swaps work. `overrides`,
  `spots` and `last_spot` count and expose its activity.
- **Opponent-profile hook (reserved):** `opener_class(o, opener_pos) -> str | None`. A label such as
  `'reg_wide'` or `'reg_tight'` selects that table class when it exists, otherwise the default class.
  To train such classes, give the trainer's opponents a profile label and key the cells by it. Nothing
  in the tree depends on this yet.
- **Postflop range hint:** `LargeOpenDefense.spot_info(o)` / `parse_spot(o, is_fish)` returns the
  parsed context (size, seat, opener class, opener seat). An opponent-range module could use it to widen
  a 60-70% opener's range after a defended large open. Today `equity_policy.preflop_weight` treats every
  raiser alike.
- The live client is untouched. To wire it later, after `FishPreflop` in `scripts/openpoker_client.py`:
  `policy = LargeOpenDefense(policy, LargeOpenTable.load(path), z=2.0)` behind an off-by-default flag.

## Commands

```bash
PY=.venv/Scripts/python.exe     # Windows; .venv/bin/python elsewhere
$PY scripts/build_preflop_cache.py runs/bot/pressure-fresh-001/base-guard.json --out runs/cache/preflop-cache.json
$PY scripts/train_large_open.py --out runs/large-open/train-001 --time-budget 2400 --save-every 500
$PY scripts/large_open_report.py runs/large-open/train-001/table.json
$PY scripts/large_open_benchmark.py --table runs/large-open/train-001/table.json --deals 8192 \
    --seed 3110000000 --arms v8 lo lo_z2 best --out runs/large-open/screen-002
$PY scripts/large_open_benchmark.py --table runs/large-open/train-001/table.json --deals 4096 \
    --seed 3300000000 --z 2 --arms v8 off lo_z2 ctx --contexts '3.5|ip|reg' '3.5|bb|reg' \
    --out runs/large-open/confirm-001
$PY -m pytest tests/test_large_open.py
```

Raw per-deal outcomes (seed, seats, stacks, spot, and per arm the net, action digest, override flag and pot), training
samples and the cache are in `runs/` (gitignored). The table and the run summaries are in `artifacts/large-open/`.

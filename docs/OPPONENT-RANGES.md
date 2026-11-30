# Opponent-specific equity ranges (experimental, off by default)

Status: **experimental, not promoted.** Nothing changes in v8-fast unless a caller
replaces a fallback's `RANGE_MODEL`. On a fresh-seed confirmation the full candidate
is +4.0 BB/100 [-3.4, +11.3] over v8-fast: positive, not significant, and mostly from
big pots. Keep it experimental.

## What it does

Range model v3 (`equity_policy.calibrated_range`) gives every opponent the same
range: the v1 preflop prior (every preflop raiser weighted toward Chen >= 9) times
population class multipliers per postflop line. `poker/opponent_ranges.py` fits a
profile per opponent from public evidence only and builds that opponent's range:

| Evidence | Use |
|---|---|
| Open / limp / 3-bet / flat frequencies | width of a top-X% (Chen order) range per preflop category |
| Open-raise size (<=2.75, <=3.75, >3.75 BB) | per-size widths, only for players who mix sizes; set by the ratio of shown-hand percentiles between sizes (a heuristic: selection bias need not cancel across sizes) |
| Per-street line rates (bet / raise / call / check / fold) | logistic re-tilt of the v3 class multipliers so a frequent bettor's bets are less value-heavy; equal rates reproduce v3 exactly |
| Exposed showdown cards | "fuzz" mix with any two cards (share of shown hands outside the fitted width); never sets a width directly |

Every estimate is shrunk to the population with pseudo-counts (`Shrinkage`), and
the profile prior is mixed with the v3 prior with weight `n / (n + 30) * alpha_max`.
No evidence means exactly the v3 range (tested bit for bit). Hero cards, unexposed
cards and simulator state are never read. Hand ids are deduplicated.

## API

```python
from poker.opponent_ranges import RangeProfileBook, ProfileRangeModel, attach
book = RangeProfileBook.load('book-all.json')          # schema opponent-ranges-v1
model = ProfileRangeModel(book.profile_for)            # preflop=/postflop= to ablate
attach(policy.fallback, model)                         # instance RANGE_MODEL; attach(fb, None) restores v3
model.bind({position: name, ...})                      # before each decision
```

Integration points touched (all default-identical): `equity_policy.opponent_ranges`
accepts a model object, `calibrated_river_solver.propose(o, baseline, model='v3')`,
and `RiverSolverFallback` passes its `RANGE_MODEL` to the river solver. The OpenPoker
client accepts an optional `--opponent-ranges PATH` frozen profile book and binds
its position-to-name map before each decision, even without `--opponent-stats`.
Omitting the flag preserves the baseline. Profiles are fitted offline; this option
does not update the book during play. Nothing has been enabled on the live bot.

## Tools

* `scripts/build_policy_cache.py CHECKPOINT --preflop-only --out cache.json`: portable
  playable cache (no /tmp). Keeps street-0 rows only, which is decision-identical for
  `learned_postflop=False` builds (v5-fast and later). The checkpoint is only read.
* `scripts/range_profiles.py --session S --trace T --out-dir D`: public-only live
  ingestion (`poker/opponent_range_logs.py`), chronological 60/20/20 split, selection
  of `alpha_max` and the line pseudo-count on the middle share, report on the last
  share; writes `book-train.json`, `book-all.json`, `live-validation.json`.
* `scripts/range_profile_benchmark.py`: single-process paired benchmark (see its
  docstring): sticky no_code fish, tight 3 BB regulars, wide aggressive 3.5-4 BB
  regulars that barrel, v7-fast copies; profiles trained on disjoint seeds.

## Evidence

Checkpoint sha256 d553036c... (read-only); preflop cache sha256 fcdfbbef.... Live
snapshot of `runs/openpoker-20261128-094800` (session sha256 7b4d2c41..., trace
03e36818..., 3,521 hands, 0 duplicate results, 2,977 exposed holdings, 428 with a
known board). Summary, hashes and per-field CIs: `artifacts/opponent-ranges/summary.json`;
raw per-deal paired returns and action-change flags are in the run JSONs it names
(not committed).

**Live, held out** (last 20% by time, 705 hands; fitted on the first 60%, selected on the next 20%):

| Metric | v3 | profiles |
|---|---|---|
| Preflop log-likelihood of exposed holdings (631) | -6.866 | -6.823 (+0.043 / hand) |
| Full-range log-likelihood, river showdowns with known board (127) | -6.639 | -6.591 (+0.048) |
| Line-outcome log-loss (2,240 player-streets) | 1.3773 | 1.3755 |

Selected: `alpha_max` 1.0, line pseudo-count 50. The postflop re-tilt alone barely
changes likelihood on live data; almost all of the gain is preflop width.

**Simulation** (paired; baseline is v8-fast exactly as `fish_field_benchmark` `v8_fast`;
profiles trained on 600 disjoint deals per field; regulars 35% tight, 40% wide
aggressive, 25% v7):

| Run | Arm | Equal-weight delta BB/100 | +-50 BB cap | Live mix (no 5-fish) | Hands changed |
|---|---|---|---|---|---|
| Screen, 3 x 1,024 | `rp` | -10.4 [-40.4, +19.6] | -0.1 [-8.5, +8.4] | -4.4 [-38, +30] | 55 |
| | `rp_pre` | +2.8 [-26.5, +32.2] | +2.7 [-5.8, +11.2] | +13.4 [-19, +46] | 54 |
| | `rp_post` | +11.6 [-12.7, +36.0] | +7.6 [+1.0, +14.2] | +20.6 [-9, +50] | 28 |
| | `rp_sparse` (20 deals) | -2.7 [-26.9, +21.4] | +2.1 [-6.2, +10.3] | -3.9 [-25, +17] | 56 |
| Confirm, fresh seed, 3 x 8,192 | `rp` | **+4.0 [-3.4, +11.3]** | +2.8 [-1.3, +6.9] | +5.4 [-2.0, +12.7] | 504 |
| | `rp_pre` | +5.7 [-1.7, +13.0] | +2.3 [-1.4, +6.0] | +5.1 [-2.9, +13.1] | 441 |
| | `rp_post` | +3.7 [-3.8, +11.1] | +2.4 [-1.0, +5.8] | +4.2 [-5.1, +13.4] | 267 |
| both | `rp_neutral` (empty book) | 0.0 | 0.0 | 0.0 | 0 |

Confirmation per field (`rp`): 4 fish + 1 reg +11.7 [-0.5, +23.9]; 3 + 2 -1.4
[-10.7, +7.8]; 2 + 3 +1.7 [-14.2, +17.6]. In big pots (>= 50 BB, 917 deals) `rp`
gained +937.5 BB; all other pots +40.5 BB. Replays of 160 deals per field were
identical and no hero action was illegal. About 2% of hands change at all, because
profiles only move postflop equity thresholds.

## Limits

* Not significant on 24,576 paired deals, and the screen's `rp_post` capped result
  did not reproduce. Gains are mostly in big pots, which depend on how the simulated
  opponents play them.
* Simulated profiles are keyed by style with hundreds of hands each. Most live names
  have far fewer (113 of 241 with 50+ hands), so the live effect is smaller after shrinkage.
* Live line-rate validation shows almost no gain; preflop width carries the model.
* Chen order is assumed within each width; the fuzz term absorbs some of the mismatch, not all.
* A live `all_in` with no wire event is treated as a raise; boards are known only when
  the hero saw the river.
* The optional client wiring was added after the reported benchmark runs; its mapping
  and existing client behavior pass the client regression suite. Combined-policy
  performance still requires a separate paired benchmark.
* Showdown visibility depends on action, strength, and bet size. The size-tell ratio
  is therefore a shrunk hypothesis, not an unbiased range estimator.

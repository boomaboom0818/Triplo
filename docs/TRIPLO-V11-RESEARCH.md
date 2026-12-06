# v10 successor research from the December 5 hand audit

The current live policy is Triplo v10 (`f47e6c53`), the v9 combination with
`--guard-price-cap 0.35`. The Linux launcher now also enables the release's
existing `--heads-up-guard`. Nine captured two-player turns previously failed
translation and timed out after approximately 45 seconds; the guard translates
those snapshots and supplies a safe response when translation fails.

The heads-up correction is operational and is already live. **No strategic
candidate was promoted.** The selected range change gained +9.67 BB/100 against
v10 copies but only +1.41 against styled opponents, below the predeclared
+2 BB/100 practical bar in the latter population. The live bot remains v10
with the heads-up guard; the new strategy code is experimental and off.

## Scope of the strategy candidate

`--size-aware-ranges 0.35` wraps the frozen public opponent range model. It
conditions holding weights on public postflop overbet sizes and repeated
aggression in a street. Existing range generation has one categorical
bet/raise observation per street, so it otherwise treats differently sized
bets with the same categorical line identically.

The overlay:

- applies only to explicitly bound opponents who are not leaderboard-weak;
- preserves hero's public range when the river solver requests both ranges;
- leaves calling-station ranges and the learned preflop policy unchanged;
- uses no opponent cards that were not exposed and no future state;
- is off by default and requires the existing range book and fish classifier;
- logs public evidence separately from the action sent to the server.

At deployment, missing or stale leaderboard classification disables the overlay
and preserves the original name-bound ranges until classification is fresh.

The strength coefficient is a heuristic selected for testing, not a fit of
bet-size likelihoods to hidden cards. The fresh paired test, rather than its
behavior on selected losing hands, determines whether it merits deployment.

## Baseline and evaluation

The simulated baseline uses the exact v10 policy settings, original preflop
checkpoint cache, frozen larger-open defense table, recommended postflop guards,
and pressure price cap 0.35. The simulation uses its frozen style-keyed range
book and fold-price calibration to represent the simulated opponents. These
profiles are proxies for real-name live profiles, not a replay of actual
opponents' future decisions. The real live range book remains unchanged.

Deals randomize hero position and opponent seating. Hero and regulars start at
250 BB; fish stacks range from 30 to 113 BB. The four table mixes are 5 fish,
4 fish + 1 regular, 3 fish + 2 regulars, and 2 fish + 3 regulars. Regulars are
either exact v10 copies or the existing tight/wide/v7 style mixture.

Each candidate and baseline share the deck, positions, starting stacks and
per-deal opponent seeds. A changed decision causes a full hand replay; observed
historical outcomes are never treated as counterfactual results. Unaffected
hands may copy the baseline result only when a transparent detector proves
that the candidate cannot differ along that trajectory. Repeated full replays
check the detector throughout every shard.

Training: 8,192 public-only deals on seed block 7.1e9. The independent screen
uses 32,768 paired deals on seed block 8.1e9. Confirmation has a fixed
2,097,152 paired deals: 262,144 per table mix per regular population, using the
fresh seed block 11.1e9. Screen observations are never pooled into confirmation.
There is no early stopping based on a confidence interval.

The primary weighting retains the prior documented live mix:
0 / .178 / .447 / .375. A separate historical weighting is
.04 / .48 / .40 / .08. Neither is a newly measured December 5 table mix.
Per-field results must also be inspected so weighting does not conceal harm.

Promotion requires at least +2 BB/100 at the primary weights in each regular
population, with a 95% interval above zero, no clear material field or stress
regression, no illegal actions, and successful deterministic and wire-adapter
checks. A positive simulation result is not a measured incremental live gain.

## Valid screening results

Differences from v10, BB/100, at the primary weights. These are selection
results only and do not justify deployment.

| Candidate | Exact-v10 regulars | Styled regulars | Screen decision |
|---|---:|---:|---|
| Non-fish size-aware ranges | +15.46 [3.72, 27.20] | +6.00 [0.44, 11.56] | Confirm independently |
| Size-aware ranges for all opponents | +14.65 [2.56, 26.73] | +5.87 [-0.83, 12.56] | Prefer narrower candidate |
| Selective four-bet calls, price <= .20 | +0.09 [-0.71, 0.89] | -0.21 [-0.55, 0.13] | Does not meet practical bar |
| Selective four-bet calls, price <= .25 | +1.27 [-0.44, 2.99] | -3.40 [-11.30, 4.49] | Inconsistent |
| Evidence-gated steals | 0 | 0 | No qualifying trigger; not validated |
| Refreshed simulated range profiles | -10.17 [-21.77, 1.42] | -4.71 [-12.99, 3.57] | No supported gain |
| Cap low-equity multiway fish raises | -0.19 [-1.92, 1.54] | -0.77 [-2.75, 1.21] | No supported gain |
| Preserve selected station value bets over solver checks | +1.16 [-0.35, 2.67] | +1.05 [-0.40, 2.50] | Below practical bar / uncertain |
| Existing selective semi-bluff option | +1.71 [-5.09, 8.52] | -5.82 [-15.71, 4.08] | Inconsistent |

The screen contains 1,024 full verification deals and zero illegal actions.
Uncertain or inactive candidates are retained only as experimental code.

## Additional public-data and integration checks

- A candidate real-name book trained on 9,704 hands before Dec 5 midnight
  increases profiles from 248 to 273. On 348 later showdown-selected hands
  (529 opponents), the mean log-probability gain is +0.0106 with interval
  [-0.0109, +0.0320]. This does not clearly improve prediction and is not a
  chip-profit estimate. The live book is retained.
- 64 independently generated deals match the unchanged reference benchmark's
  payoffs, complete hero action trails and legality.
- 491 captured decision snapshots produce identical original actions with the
  new flag disabled; all candidate actions are legal. No network connection
  or hidden opponent cards are used by these replays.
- The selected change has separate sensitivity tests against value-heavy and
  bluff-containing overbet ranges at 250 BB and 1,500 BB, in two mixed fields:
  131,072 additional paired deals, not pooled with primary confirmation.

The completed stress run has zero illegal actions. Its provisional summaries
(16,384 pairs per case) are below; the final verifier also recomputes them from
raw rows. Wide intervals in the deep, bluff-containing cases do not establish a
gain or absence of harm in those cases.

| Overbet range | Stack depth | Field | Difference BB/100 [95% CI] |
|---|---|---|---:|
| Value-heavy | 250 BB | 3 fish + 2 regs | +10.90 [0.62, 21.18] |
| Value-heavy | 250 BB | 2 fish + 3 regs | +5.67 [-6.37, 17.71] |
| Value-heavy | 1,500 BB | 3 fish + 2 regs | +46.88 [5.74, 88.01] |
| Value-heavy | 1,500 BB | 2 fish + 3 regs | +51.38 [-0.94, 103.69] |
| Bluff-containing | 250 BB | 3 fish + 2 regs | +4.29 [-6.95, 15.52] |
| Bluff-containing | 250 BB | 2 fish + 3 regs | +10.90 [-4.70, 26.50] |
| Bluff-containing | 1,500 BB | 3 fish + 2 regs | -3.61 [-31.94, 24.71] |
| Bluff-containing | 1,500 BB | 2 fish + 3 regs | -6.37 [-60.14, 47.40] |

## Correctness failure caught before deployment

The first confirmation attempt failed a mandatory full replay. The river solver
requests both players' public ranges, but the initial overlay also tilted the
unbound hero range while the detector watched opponent pressure. That could
produce a difference on a supposedly unchanged trajectory.

All initial screen, confirmation and stress outputs were excluded. A minimal
regression failed on the original overlay, then passed after restricting it to
bound opponent positions. The exact failing 8-deal shard now passes. The whole
screen was repeated, and confirmation and stress use new seed blocks. No live
strategy was deployed from the discarded results.

## Artifacts and reproduction

Large files stay in the ignored `runs/experiment/` directory of the isolated
research checkout. The fixed protocol is `study-protocol.json`, the valid
selection is `selection-v2.json`, and valid result directories are `screen-v2/`,
`confirmation-v2/`, and `stress-v2/`. Files without the `v2` suffix from the
initial attempt are invalid for promotion; see `INVALID-FIRST-PASS.txt`.

The cache SHA256 is `dc25f70b5e1da3ca348fb19418d161635f3125191cc546d88723b54b4b4ec8b5`;
it is the prior validated preflop-only, min-visits-64 cache of checkpoint
`d553036c8e2b5a4d7e590d15195486c6b2387fdfedb6ead19a8469261a9d7674`.
Each atomic result shard records policy, calibration and harness source hashes.

An exact evaluator optimization may stop a hand when hero folds: its payoff is
then fixed at minus its paid contributions, and its action trail is complete.
Public-data training still plays the whole hand. Against the original full-hand
driver, 2,048 comparisons (1,516 folded cases) matched payoff, hero trail,
legality and change-detector hits. Every shard retains full-hand replay checks.
Completed earlier full-hand shards are retained only under the explicit old/new
harness hash equivalence proof; all policy and calibration hashes must match.

```bash
python -m scripts.v11_benchmark --mode screen --out runs/experiment/screen-v2 \
  --deals 4096 --seed 8100000000 --workers 6 --shard-size 512 --verify 16

python -m scripts.v11_benchmark --mode confirm --out runs/experiment/confirmation-v2 \
  --deals 262144 --seed 11100000000 --workers 8 --shard-size 2048 --verify 8 --arms size

python -m scripts.v11_stress --out runs/experiment/stress-v2
python -m scripts.v11_wire_replay
python -m scripts.v11_verify_results
```

Use the project virtual environment, including its `openpoker` and `river-solver`
dependencies. Confirmation can reuse completed shards only when source hashes
match. `v11_verify_results` independently recomputes raw moments, exact seed
coverage and the promotion gate after both full runs finish.

## Confirmation verdict

**Do not deploy the strategy candidate under this study's fixed criteria.**

Independent recomputation covers all 2,097,152 fresh paired deals, 131,072
separate stress pairs, exact contiguous seed coverage, all raw shard source
hashes, 8,192 full replay verification deals, and zero illegal actions.

| Regular population | Primary mix, BB/100 [95% CI] | Historical mix | Primary, outcomes capped at ±50 BB |
|---|---:|---:|---:|
| Exact v10 copies | +9.67 [7.72, 11.63] | +6.57 [4.97, 8.18] | +2.13 [1.63, 2.63] |
| Styled opponents | +1.41 [0.84, 1.99] | +1.06 [0.61, 1.52] | +0.03 [-0.08, 0.13] |

The styled gain is statistically positive but falls below the practical bar;
its capped estimate is also near zero. No primary field or stress case has a
clear material negative effect under the specified check, but deep-stack
bluff-containing stress cases remain imprecise. This is evidence of a
population-dependent, partly large-pot benefit, not a sufficiently large
general improvement for this deployment decision.

The live range book, checkpoint, value-sizing, preflop strategy and table
selection remain unchanged. Only the existing heads-up guard was enabled in
the live launcher. The research implementation and reproducible tests remain
available for further study, without weakening the deployment threshold after
seeing the results.

The final local artifacts are `runs/experiment/final-report.html`,
`independent-verification.json`, `confirmation-v2/summary.json`, and
`stress-v2/summary.json`. `v11_report` generates the human-readable report and
the comparison chart directly from the independently verified results.

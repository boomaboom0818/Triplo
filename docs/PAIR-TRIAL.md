# Pairwise improvement tests (2026-11-30)

All three requested pairs were tested against unchanged v8-fast on **32,768
fresh paired deals per candidate** (8,192 in each of four table types). All
have positive point estimates, but none establishes an improvement on the
predeclared equal-table primary metric. Production remains unchanged.

## Primary results

Each table type receives equal weight. Differences are paired uncapped net
BB/100 against v8-fast. The simultaneous intervals use a Bonferroni correction
for the three candidate-v8 comparisons (normal critical value approximately
2.394). The ordinary intervals are also shown so the adjustment is explicit.

| Pair | Difference BB/100 | Ordinary 95% interval | Simultaneous 95% interval | Changed deals |
|---|---:|---|---|---:|
| Guards + ranges | +5.76 | [-1.06, +12.58] | [-2.57, +14.09] | 959 |
| Ranges + larger opens | +4.26 | [-4.02, +12.55] | [-5.85, +14.38] | 1,171 |
| Larger opens + guards | +3.88 | [-0.95, +8.70] | [-2.02, +9.77] | 771 |

The numerical ordering does not demonstrate that one pair beats another.
These are comparisons with v8, not statistical pair-versus-pair tests.

## Table dependence

Per-field differences, BB/100 (8,192 paired deals in every row):

| Opponents | Guards + ranges | Ranges + larger opens | Larger opens + guards |
|---|---:|---:|---:|
| 5 fish | +6.74 | +6.30 | +1.28 |
| 4 fish, 1 regular | -0.46 | +9.59 | +16.52 |
| 3 fish, 2 regulars | -0.06 | -7.76 | -0.98 |
| 2 fish, 3 regulars | +16.83 | +8.92 | -1.31 |

These breakdowns are exploratory; their intervals are not jointly adjusted
over all table-type comparisons. Larger opens + guards performs best on the
four-fish table and does not show the same gain with more regulars.

The predeclared secondary weighting uses the historical live mix
(.04/.48/.40/.08 for the four rows), not a newly measured traffic distribution:

| Pair | Historical-live-weighted BB/100 | Ordinary 95% interval | Simultaneous 95% interval |
|---|---:|---|---|
| Guards + ranges | +1.37 | [-6.71, +9.46] | [-8.50, +11.25] |
| Ranges + larger opens | +2.47 | [-8.17, +13.10] | [-10.52, +15.45] |
| Larger opens + guards | +7.48 | [+0.94, +14.03] | [-0.51, +15.48] |

**Most interesting targeted follow-up: larger opens + guards on soft tables.**
Its historical-live-weighted ordinary interval excludes zero, but the interval
accounting for the three candidates narrowly crosses zero. Its primary interval
also crosses zero. This warrants independent confirmation, not promotion.

## Large outcomes

The diagnostic below selects deals where either arm's absolute payoff is at
least 50 BB. This is a large-win/loss proxy, not the actual total pot size.
All sums are raw differences in BB, not BB/100.

| Pair | Difference from large outcomes | Difference from remaining outcomes |
|---|---:|---:|
| Guards + ranges | +915.5 | +972.5 |
| Ranges + larger opens | +1,775.0 | -378.0 |
| Larger opens + guards | +1,419.5 | -149.5 |

The two larger-open pairs depend on large outcomes to offset losses elsewhere.
This is not inherently wrong, but it makes the opponent models' big-hand
behavior and sampling variance particularly important.

## Fixed protocol and validation

- Baseline: exact `fish_field_benchmark` v8-fast, original checkpoint, 250 BB
  hero/regular stacks, learned postflop off, existing solver/value/defense flags.
- Every arm shares deals, seats, stacks, and opponent RNG. Fish use the sticky
  no-code model; regulars are a mix of tight 3 BB openers, wide aggressive
  3.5/4 BB openers and v7 copies.
- Frozen book: `artifacts/opponent-ranges/book-sim.json`. Frozen learned table:
  `artifacts/large-open/table-train-001.json`, z=2. No refitting or tuning on
  evaluation hands. The pairs were not jointly retrained.
- Seeds: 911000000, 912000000, 913000000, 914000000, with 8,192 consecutive
  deals per field. These are separate from the earlier trials.
- Smoke tests verified each pair's component construction, legality and
  deterministic behavior. All 256 full-run replay checks matched and no hero
  action was illegal. The model/policy files were unchanged by this task;
  the existing 150-test result is recorded in `docs/IMPROVEMENT-TRIAL.md`.
- Independent NumPy calculations from the committed compressed raw returns
  reproduce every primary mean and stratified standard error.
- Real-name profiles are usually sparser than the simulated style-level
  profiles. Actual live stack depths and opponent composition can differ.

## Reproducible evidence

`artifacts/pair-trial/` contains the protocol, summary, and all 32,768 synthetic
per-deal returns in `paired-returns.jsonl.gz` (baseline plus all three pairs).
The summary records source/cache/table hashes, source report hashes, component
usage, seed ranges and intervals. Usage counters include replay hands.

Full local reports:

- `runs/integration/pairs-fish5-fish4-8192.json`
- `runs/integration/pairs-fish3-fish2-8192.json`

The recorded command arguments are in those reports. With them present, run
`python artifacts/pair-trial/summarize.py` from this worktree to regenerate the
summary and compact raw artifact. Without the full local reports, the committed
gzip still contains all numeric outcomes required to independently recompute
the estimates.

No pair was enabled on the live OpenPoker bot. No files were pushed or released.

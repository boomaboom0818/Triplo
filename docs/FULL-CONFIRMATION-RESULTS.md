# Full-combination confirmation results (2026-11-30)

The frozen combination of opponent ranges, trained larger-open defense and
postflop guards **improves on v8-fast in the tested simulated fields**. Fresh-only
primary result: **+5.56 BB/100 [95% interval +4.11, +7.01]**. The interval is
**91.6% narrower** than the earlier 12,288-deal trial. This confirms a positive
simulated gain against v8, not superiority to every pair or live profitability.
At the end of this experiment, live v8 and its checkpoint were unchanged.
The subsequent user-authorized release is documented in [Triplo v9](TRIPLO-V9.md).

## Sample and stopping rule

- User-authorized window: 19:27:01–20:17:01 UTC. The main parallel supervisor
  ran from 19:37:07 to 20:16:51 UTC; initial compute, cache-equivalence checks
  and supervisor preparation occupied the earlier part of the window.
- Supervisor stopped automatically at 20:16:51.519 UTC, before the hard deadline.
  No confirmation workers remained when final analysis started.
- 945 completed shards, totaling 1,935,360 paired deals, were saved. Analysis
  uses the frozen contiguous prefix of **235 complete four-field rounds**:
  **1,925,120 paired deals**, 481,280 per field. Five completed tail shards
  (10,240 pairs) and unfinished shards are excluded mechanically, not by outcome.
- The primary comparison uses the original three mixed fields, giving
  **1,443,840 paired deals**. The all-fish field is a secondary extension.
- Earlier selection-stage results and the initial fixed-size confirmation
  stage are separate; neither is pooled into the fresh primary estimate.

## Estimates

Differences are paired uncapped net BB/100 versus exact v8-fast settings, with
stratified per-deal normal 95% intervals. One candidate was frozen before the
new deals. There was no significance-based stopping or tuning during the run.

| Comparison | Paired deals | Difference BB/100 | 95% interval |
|---|---:|---:|---|
| Earlier selection trial, same mixed fields | 12,288 | +10.06 | [-7.28, +27.40] |
| **Fresh primary confirmation, same mixed fields** | **1,443,840** | **+5.56** | **[+4.11, +7.01]** |
| Fresh confirmation, all four fields equally weighted | 1,925,120 | +5.32 | [+4.14, +6.50] |
| Fresh confirmation, historical live-table weights | 1,925,120 | +5.34 | [+3.83, +6.84] |
| Fresh primary, per-hand outcomes capped at ±50 BB | 1,443,840 | +3.10 | [+2.42, +3.78] |

The round-cluster sensitivity interval is **[+4.13, +6.99]**, close to the
primary interval. The fresh estimate is smaller than the earlier selected
point estimate, while its uncertainty is substantially reduced.

## Field stability

Every field has a positive estimate and an ordinary 95% interval above zero:

| Opponents | Paired deals | Difference BB/100 | 95% interval |
|---|---:|---:|---|
| 5 sticky fish | 481,280 | +4.60 | [+2.79, +6.41] |
| 4 fish, 1 regular | 481,280 | +4.22 | [+1.97, +6.48] |
| 3 fish, 2 regulars | 481,280 | +6.66 | [+4.11, +9.20] |
| 2 fish, 3 regulars | 481,280 | +5.80 | [+3.08, +8.52] |

These field breakdowns are stability diagnostics; the three-field aggregate
above is the predeclared primary result. Historical live weights are
.04/.48/.40/.08 and are not a newly measured current traffic mix.

## Integrity and resources

- All 940 included shard reports passed raw-file hash, frozen cache/table/
  calibration, source consistency, legality and deterministic replay checks.
- **Zero illegal actions; 7,520 replay outcomes matched.**
- Independent chunked NumPy recomputation from all 1,925,120 compressed numeric
  rows verified seeds/order, every field's counts, sums, sums of squares,
  capped returns, changed-action counts, baseline/candidate payoffs, primary
  standard error and round-cluster interval.
- All frozen input hashes matched after completion. The smaller inference cache
  had already matched the full cache in 512 action-trail/payoff comparisons.
- Workers used one numerical-library thread each and below-normal priority,
  with two logical CPUs outside worker affinity. Memory-based admission adjusted
  concurrency up to 30 workers. No simulation failures occurred.
- At the 30-minute health check, conservative warmed-worker memory reservations
  were limiting CPU use. The infrastructure-only reservation adjustment raised
  measured CPU use from about 61% to about 96%; incomplete owned workers were
  retried with exactly the same seeds. Completed shards were retained. The
  frozen candidate, baseline, deadline and sample-selection rule did not change.

## Interpretation and remaining limits

This is a supported improvement over v8 within the frozen simulator population.
It is enough to advance the complete candidate to further deployment evaluation;
it is not a measurement of its incremental live OpenPoker profit. Simulated
style-level profiles are richer than many real-name profiles. Hero/regular
stacks are fixed at 250 BB, and the opponent families remain approximations.
The combined policy was composed from the frozen components, not jointly
retrained. This run does not establish that it beats the individual pairs.

Uncapped gain still depends heavily on large wins/losses: across the three
primary fields, deals with either arm's absolute payoff at least 50 BB contribute
+94,039.5 BB of paired difference; remaining deals contribute -13,750.0 BB.
This threshold describes payoff size, not actual total pot size. The positive
capped result and agreement across fields/rounds provide additional support,
without eliminating opponent-model uncertainty.

## Reproduction and saved data

Committed evidence in `artifacts/full-confirmation-50m/`:

- `summary.json`: estimates, raw statistics, hashes, field results and exclusions.
- `protocol.json`: frozen settings, seeds, deadline and complete-prefix rule.
- `independent-verification.json`: independent numerical checks.
- `cache-equivalence.json`: full/pruned cache validation.

Large raw files remain local under `runs/full-confirmation-50m/`:

- `shards/*.json` and `shards/*.done.json`: complete raw reports and their hashes.
- `paired-returns.jsonl.gz`: all retained numeric outcomes (about 6.6 MiB), with
  SHA256 `0c1ebf68ac38875c5a345321c8d89dae3e3463244a5ff0aef16aae76a98bec93`.
- Three health-check records and the supervisor/resource log.

To regenerate the summary from the local shards:

```powershell
python scripts/summarize_bounded_confirmation.py
```

Raw compressed columns are `[round, field_index, seed, v8_bb, candidate_bb,
action_changed]`; field order is fish5, fish4_reg1, fish3_reg2, fish2_reg3.
The unchanged original checkpoint hash is
`d553036c8e2b5a4d7e590d15195486c6b2387fdfedb6ead19a8469261a9d7674`.

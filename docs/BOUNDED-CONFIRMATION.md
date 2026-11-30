# Full-combination CPU confirmation (2026-11-30)

Final status: stopped on deadline, not deployed. See
[the results](FULL-CONFIRMATION-RESULTS.md): +5.56 BB/100 [+4.11, +7.01] on
1,443,840 fresh primary pairs, with 1,925,120 balanced pairs overall.

The user authorized a 50-minute CPU
window and unsupervised health checks every 15 minutes. The window ends at
2026-11-30 20:17:01 UTC (12:17:01 PM PST). The supervisor stops launching jobs
near that deadline and kills remaining owned workers before it; an independent
watchdog enforces the deadline if the main loop stalls.

Candidate: frozen opponent ranges + learned larger-open defense (z=2) + the
corrected recommended postflop guards. Baseline: exact v8-fast settings used
by the live client. Neither the original checkpoint nor the live process is
modified. Settings do not change based on intermediate profits.

## Resource control

- Ryzen 9 9950X, 16 physical cores / 32 logical CPUs, 32 GB RAM.
- Up to 30 workers, with two logical CPUs outside worker affinity and
  below-normal worker priority. Native numerical-library threads are limited
  to one per worker to avoid oversubscription.
- Concurrency adjusts to measured memory. Startup reservations keep RAM free;
  severe memory pressure retires only owned experiment workers, retrying their
  exact shards later. A Windows job object cleans up owned workers if the
  supervisor exits.
- Fixed fold-price calibration is reused, avoiding repeated calibration work.
- The preflop cache is pruned to the 170,107 rows that meet the frozen
  min-visits=64 gate, reducing its size to about 18 MB. The full and pruned
  caches matched 512 baseline/candidate action-trail and payoff comparisons
  across all four fields. Only the diagnostic thin-row counter may differ.
- A short four-field supervisor smoke run verified subprocess execution,
  successful completion, legality and replay checks, and clean shutdown.

## Sample selection

Each shard has 2,048 fresh paired deals in one field. Each round has one shard
for each of fish5, fish4_reg1, fish3_reg2, fish2_reg3. Seeds are
`1100000000 + field_index*100000000 + round_index*2048`, disjoint from training
and prior trials. Only the largest contiguous prefix of complete four-field
rounds enters the final estimate; partial tail rounds are saved but excluded.
This prevents faster fields or favorable partial results determining the mix.

The primary estimate uses the same three mixed fields as the previous
12,288-deal full-combination trial, with equal weights and stratified paired
95% intervals. Earlier selection-stage outcomes are not pooled into the fresh
confirmation. Four-field equal weighting, the historical live mix, capped
outcomes, large-win/loss contributions and a round-cluster interval are secondary
diagnostics. The initial fixed 65,536-deal confirmation stage remains separate.

## Monitoring and finalization

Authoritative local run directory: `runs/full-confirmation-50m/`.

- `protocol.json`: frozen settings, source hashes, seeds, budget and selection rule.
- `status.json`: atomic heartbeat, worker PIDs, memory, progress and failures.
- `supervisor.log`: launches, completions, resource retirements and errors.
- `shards/*.done.json`: completion markers with raw report hashes.
- `cache-equivalence.json`: cache validation evidence.

T3 checks are scheduled in the parent thread for 19:42:01, 19:57:01 and
20:12:01 UTC, with final analysis at 20:17:01 UTC. These are one-time tasks,
not recurring tasks left running indefinitely.

After the supervisor stops, run:

```powershell
python scripts/summarize_bounded_confirmation.py
```

The summarizer reads one shard at a time, verifies hashes, legality and replay
checks, calculates fresh-only estimates, and writes
`artifacts/full-confirmation-50m/summary.json`. Numeric per-deal returns are
compressed into the local run directory with a hash in the summary; they need
not all be loaded into RAM. The final report must compare the interval width
with the original three-field trial and state whether field results agree.
No deployment is implied by this compute authorization.

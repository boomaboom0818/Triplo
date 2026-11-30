# Triplo improvement trial (2026-11-30)

Status: experimental, not deployed. Production remains v8-fast at `4795d19`
with the existing 2,001,520-iteration checkpoint. The larger-open training
candidate is a separate outstanding task; the results below cover opponent
ranges, postflop guards, and their combination only.

## Implementation and review

- Opponent ranges: `77f6e8a`, plus default-off client wiring in `a86c183`.
  `--opponent-ranges PATH` loads a frozen public-observation profile book.
  Sparse profiles shrink toward the existing population model; no live updates
  or training occur through this flag.
- Postflop audit and guards: original `7c5988d`, integrated as `ea77d8b`.
  The audit reconstructs stack nets, ranks large losses, and identifies
  testable hypotheses without treating every loss or fold as an error.
- Parent corrections and integration: `306d264`. `--postflop-guards` enables
  the narrow experimental preset. Nested wrappers unwrap to the core history
  policy. A regression fix prevents classifying unpaired straights/flushes as
  air. Guard diagnostics survive the temporary Stack Press fallback proxy.
- Audit figures previously called post-decision EV are now explicitly labeled
  realized outcomes. They are not expected values, causal action comparisons,
  or independent samples when several decisions share one hand.
- Shown-card ratios across open sizes are heuristic signals. Selection bias
  need not cancel across sizing buckets.

## Fresh parent evaluation

Baseline in every comparison: exact `fish_field_benchmark` v8-fast, 250 BB hero,
the original checkpoint, no learned postflop, existing value sizing and river
solver, fish isolation, and all existing preflop/turn defenses. Arms share
deals, seats, stacks, and opponent random streams. Raw paired returns and seeds
are retained in `runs/integration/` in this worktree. No profile is fitted on
evaluation deals. Intervals below are paired per-deal normal 95% intervals;
rare changed hands and simulated-opponent assumptions limit interpretation.

| Evaluation | Candidate | Deals | Paired difference, BB/100 [95% interval] |
|---|---|---:|---|
| Original range-agent confirmation | ranges | 24,576 | +3.98 [-3.37, +11.33] |
| Parent guard confirmation, six fields | corrected guard pair | 24,576 | +2.35 [-1.21, +5.90] |
| Parent sticky-fish/diverse-regular fields | corrected guard pair | 12,288 | +2.41 [+0.56, +4.27] |
| Same parent fields and deals | ranges | 12,288 | +5.28 [-7.16, +17.72] |
| Same parent fields and deals | ranges + guards | 12,288 | +7.69 [-4.85, +20.24] |

The six-field run includes original no-code fish, v7 regular copies, tight and
aggressive rule opponents, HUD exploiters and turn-stab exploiters. The second
run uses sticky no-code fish and a mix of tight 3 BB openers, wide 3.5/4 BB
openers and v7 regular copies. These are different populations; do not rank
rows from different evaluations as if they were the same experiment.

The original agent's +6.88 estimate for the recommended guard pair was assembled
from separate component arms with no observed overlapping changed hands. It
was not a direct combined-policy test. The parent ran the actual corrected
pair on a new seed. Its broad-field interval includes zero, and one aggressive
field lost 251.5 BB on a single changed hand. Therefore the claim that the pair
has no losing fields does not generalize to the fresh run.

The direct range-plus-guard test changes 349 of 12,288 deals. Its net gain is
mostly in large pots; it has not established an improvement over v8-fast.
The guards alone make smaller, more consistent gains in the sticky-fish run,
but this remains selected simulated-field evidence, not live confirmation.

## Reproduction

Original range evidence: `artifacts/opponent-ranges/summary.json` and
`docs/OPPONENT-RANGES.md`.

Parent reports (ignored local artifacts in this worktree):

- `runs/integration/guards-direct-4096.json`: six fields, seed 831000000,
  4,096 deals per field; raw per-arm returns, guard counts, baseline config.
- `runs/integration/guards-summary.json`: pooled paired estimate from those raw returns.
- `runs/integration/combined-ranges-guards-4096.json`: three fields, seed 851000000,
  4,096 deals per field, arms `v8 guards rp rp_guards`; raw paired outcomes,
  action changes, legality checks and deterministic replays.
- `runs/integration/final-code-replay-16.json`: final-source replay of the first
  16 deals of each combined field, checked against the corresponding raw rows.
- `runs/integration/postflop-audit.json` and `.md`: corrected audit of the frozen
  Neon log snapshot, with 3,428 measured hands and 3,281 matching stack crosschecks.

Original checkpoint SHA256:
`d553036c8e2b5a4d7e590d15195486c6b2387fdfedb6ead19a8469261a9d7674`.
Inference caches are read-only derivatives, not replacement trained models.

Final-code diagnostic persistence was corrected after the long benchmarks had
already imported their modules. The change affects logging only; final-source
sample replays check the recorded outcomes. Do not silently replace the source
hashes recorded by the original runs.

No experiment has been enabled on the running OpenPoker bot. Evaluate the
larger-open candidate and its combinations separately before selecting a build.

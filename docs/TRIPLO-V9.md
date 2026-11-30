# Triplo v9 (2026-11-30)

v9 is the confirmed full combination: frozen opponent-name equity ranges,
larger-open defense at z=2, and the corrected recommended postflop guards.
It retains the v8-fast base checkpoint and table-selection settings. This
release is separate from the earlier unsuccessful v9 size-translation research.

The [fresh confirmation](FULL-CONFIRMATION-RESULTS.md) found +5.56 BB/100
[+4.11, +7.01] versus exact v8-fast settings over 1,443,840 primary pairs.
All four simulated fields were positive. Live-name profiles are sparser than
the simulated style profiles, so this is not a prediction of the live gain.
The large run tested the full combination against v8, not against every pair.

## Prepare profiles

Install the `openpoker` and `river-solver` extras. Keep the original checkpoint,
accumulated `opponent-stats.json`, and completed session/trace log snapshots
outside Git. The checkpoint's SHA256 is
`d553036c8e2b5a4d7e590d15195486c6b2387fdfedb6ead19a8469261a9d7674`.

Fit actual opponent names using the frozen confirmation settings. This refits
public data only; it does not select parameters based on fresh profits:

```sh
python -m scripts.fit_live_ranges --session runs/snapshot/session.jsonl \
  --trace runs/snapshot/trace.jsonl \
  --settings artifacts/opponent-ranges/book-sim.json \
  --out runs/live-ranges/book.json
```

The `--settings` book supplies shrinkage values only. Its simulated profile
keys are not copied. Unknown or sparse live opponents fall back or shrink
toward the population. The book stays frozen during a session; the existing
calling/folding opponent stats continue updating after hands.

## Start and verify

Use a versioned source snapshot made with `git archive`, retaining its commit
in `release.json`. Keep all run logs in a new directory for each start.
On Windows, after stopping the prior OpenPoker client:

```powershell
# OPEN_POKER_API_KEY must already be set privately in this shell.
.\scripts\Start-OpenPoker.ps1 -Version v9 `
  -Python C:\Triplo\.venv\Scripts\python.exe `
  -Checkpoint C:\Triplo\runs\bot\pressure-fresh-001\base-guard.json `
  -OpponentStats C:\Triplo\runs\bot\opponent-stats.json `
  -ProfileBook C:\Triplo\runs\live-ranges\book.json `
  -RunDirectory C:\Triplo\runs\openpoker-v9-session
```

Use `-DryRun` first to validate paths and inspect arguments and artifact hashes
without authenticating. The launcher refuses a second local OpenPoker client,
starts hidden, preserves the caller's key environment, and writes a manifest
without credentials. `-KeyFile` supports a private temporary credential file.

Verify `stderr.log` reports the original checkpoint hash, learned postflop OFF,
all v8 flags, frozen opponent ranges, postflop guards ON and larger-open defense
ON with gate 2.0. Check `session.jsonl` for joined tables and accepted action
acknowledgements. A running process alone does not prove successful deployment.

## Stop or roll back

```powershell
.\scripts\Stop-OpenPoker.ps1 -Manifest C:\Triplo\runs\openpoker-v9-session\manifest.json
.\scripts\Start-OpenPoker.ps1 -Version v8 `
  -Python C:\Triplo\.venv\Scripts\python.exe `
  -Checkpoint C:\Triplo\runs\bot\pressure-fresh-001\base-guard.json `
  -OpponentStats C:\Triplo\runs\bot\opponent-stats.json `
  -RunDirectory C:\Triplo\runs\openpoker-v8-rollback
```

Stop targets only Python OpenPoker processes whose command includes that exact
run's session log. The v8 launcher omits all three additions. It keeps the same
original checkpoint, accumulated stats, 250 BB buy-in and table selection.
Never launch both clients together. Existing Chipzen launchers are separate.

## Local deployment record

The release source, private live-name book and logs are stored under the original
project's ignored `runs/releases/` and `runs/deployments/` directories. The local
run manifest records source commit, artifact hashes and process identity.
Credentials, raw live logs and the large base checkpoint are not uploaded.

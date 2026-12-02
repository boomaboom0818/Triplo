# No Limp (`--no-limp`): tested and rejected (2026-12-02)

**Result: do not enable.** Replacing Triplo v9's first-in limps with open raises
or folds lost money against exact v9 in every simulated field. The best rule,
which raises every limp, scored **-2.78 BB/100 [-5.22, -0.34]** at the current
v9 live table mix in the fresh confirmation (786,432 paired deals). Folding
limped hands cost 15-55 BB/100. The flag stays in the client, off by default, so
the experiment can be repeated. Live v9 is unchanged.

## The suspected leak

In v9's live logs, the learned preflop policy (`decision_source ==
'learned_policy'`) open-limped 188 of its first-in entries outside the big blind
(205 of 679 counting all sources and spots). These included premium hands and
early-position junk. OpenPoker's no_code fish almost never limp themselves, so
the idea was that a limp only invites a raise. That part holds: **68% of
Triplo's live limps were raised behind**. After those raises Triplo re-raised
35%, called 30% and folded 35%.

## What the flag does

`poker/no_limp.py` wraps the learned `HistoryPolicy`. It acts only when the
learned row returns `call` while hero is first in: preflop, every earlier
preflop action a fold (live short-handed padding is folds too), hero not in the
big blind, and a call price to pay. The small blind completing counts as a limp.
It then applies a per-position Chen floor:

- **At or above the floor:** raise to the learned row's most likely open size
  (2 BB or 2.5 BB; 2.5 BB if the row has no raise mass).
- **Below the floor:** fold.

The flag leaves everything else alone: learned raises and folds, fallback and
safeguard actions (including AA), over-limps and big-blind checks. The policy RNG
is consumed exactly as before, so every later decision stays paired. The
default floors raise every limp, which was the best rule found. The live client
labels converted decisions `decision_source: 'no_limp'` and logs the original
action. The simulator builds the same wrappers in the same order as the client,
so it runs the code that would run live.

## Method

`scripts/no_limp_benchmark.py` seats one hero among the four fields from the
v8 study: 5 fish; 4 fish + 1 regular; 3 fish + 2 regulars; 2 fish + 3 regulars.
Fish stacks are 30-113 BB; hero and regulars have 250 BB.

- **Fish:** `StickyFish`, the no_code model used in the v9 confirmation.
- **Regulars:** exact v9 copies.
- **Hero:** v9 exactly as the live flags build it: v8-fast fallback with fish
  exploit, frozen range book, postflop guards, and large-open defense with
  z=2.
- **Frozen inputs:** the playable cache, range book, large-open table and
  measured profiles match the v9 confirmation hashes (`dc25f70b…`, `172de5f8…`,
  `0ebb91ac…`, `599dab77…`).

In this sim, v9's first-in mix matches live closely:

| Position | Raise, sim | Raise, live | Limp, sim | Limp, live | Fold, sim | Fold, live |
|---|---|---|---|---|---|---|
| UTG | 27% | 27% | 14% | 15% | 59% | 58% |
| HJ | 29% | 30% | 16% | 13% | 55% | 57% |

Arms only diverge once a learned first-in limp happens, and every seat's RNG is
reseeded per deal. So each deal is played by v9 with a detect-only wrapper, and
candidate arms are replayed only on limp deals, about 7% of deals. The first
16-64 deals per field and shard are fully replayed by every arm and by an
unwrapped v9; any mismatch aborts the run. There were 0 mismatches and 0
illegal actions.

Deltas are paired, arm minus v9, in BB/100, with normal 95% intervals.
Weighted rows combine the field estimates using two table mixes:

- **v9 live mix:** .00 / .20 / .42 / .38 (fish5 / fish4_reg1 / fish3_reg2 /
  fish2_reg3), from v9's last table check at 5-opponent tables.
- **Historical mix:** .04 / .48 / .40 / .08.

## Tuning (seed block 300,000,000; 49,152 paired deals per field)

Each candidate rule converts every learned first-in limp. The Chen floors are
listed as (SB, UTG, HJ, CO, BTN):

| Rule | Floors | 5 fish | 4F+1R | 3F+2R | 2F+3R | v9 live mix |
|---|---|---|---|---|---|---|
| (a) raise all | none (raise every limp) | -12.1 [-21.0, -3.2] | -4.6 [-12.8, +3.7] | -0.1 [-8.2, +8.1] | -0.2 [-8.0, +7.6] | **-1.0 [-5.8, +3.8]** |
| (a') raise all, keep SB limps | none (SB limps kept) | -12.1 | -3.7 | -0.1 | -0.3 | -0.9 [-5.7, +3.9] |
| (b) wide | 5, 6, 5.5, 5, 4 | -19.2 | -9.2 | -1.3 | +0.4 | -2.2 [-6.9, +2.5] |
| (b) mid | 6, 7, 7, 6, 5 | -25.4 | -12.6 | -1.5 | +0.7 | -2.9 [-7.5, +1.7] |
| (b) mid, keep SB limps | as mid; SB limps kept | -24.0 | -11.7 | -1.5 | +0.8 | -2.7 [-7.3, +1.9] |
| (b) tight | 7, 9, 8, 7, 6 | -36.0 | -19.2 | -6.1 | -0.5 | -6.6 [-11.1, -2.1] |
| (b) row | drop the call from the learned mix | -15.5 | -6.3 | -1.2 | -1.3 | -2.3 [-7.0, +2.5] |
| (c) fold all | none (fold every limp) | -54.8 | -38.3 | -17.5 | -14.5 | -20.5 [-25.2, -15.8] |

Rule (a), raising every limp, was best in every fish-heavy field and tied
elsewhere. It was selected. Keeping small-blind limps made no material
difference, so the flag keeps the simpler never-limp rule.

## Confirmation (fresh seed block 900,000,000; 196,608 paired deals per field)

| Field | v9 BB/100 | Raise all | Mid floors | Fold all |
|---|---|---|---|---|
| 5 fish | +275.8 | -4.70 [-9.11, -0.28] | -18.43 [-23.01, -13.85] | -55.13 [-60.35, -49.91] |
| 4 fish, 1 regular | +184.8 | -6.21 [-10.34, -2.08] | -12.24 [-16.36, -8.11] | -35.90 [-40.23, -31.57] |
| 3 fish, 2 regulars | +126.5 | -3.58 [-7.70, +0.54] | -5.96 [-9.90, -2.01] | -25.34 [-29.27, -21.42] |
| 2 fish, 3 regulars | +69.0 | -0.09 [-4.07, +3.90] | -1.18 [-4.98, +2.62] | -16.51 [-20.15, -12.87] |
| **v9 live mix** | | **-2.78 [-5.22, -0.34]** | -5.40 [-7.75, -3.05] | -24.10 [-26.42, -21.78] |
| Historical mix | | -4.61 [-7.21, -2.01] | -9.09 [-11.64, -6.53] | -30.89 [-33.52, -28.26] |

Each field had 12,318-14,845 limp deals. With per-hand results capped at
±50 BB, raise-all still scores -0.3 to -2.5 BB/100 per field.

### Why no-limp loses here

Per limp deal, by position and Chen bucket on the confirmation seed:

- Folding is worse than limping in every cell. That includes Chen < 5 junk,
  which costs -1.4 to -2.0 BB per deal at BTN, CO, HJ and SB. Limped junk still
  realises equity in cheap multiway pots and from the blinds.
- Premium limps (Chen ≥ 9) do better than raising them: raising costs about
  -1 to -5 BB per deal, depending on position. This is limp-trapping, because fish and regulars raise
  behind and Triplo re-raises.
- Middle hands (Chen 7-8.5) gain slightly from raising at UTG and HJ (+0.6 and
  +1.1 BB per deal). The effect is at noise level, and it was not used to build
  a rule from confirmation data.

### Sensitivity: fewer raises behind limps

The simulated table raises behind a limp more often than live does: 80-91%
versus 68% live. `--fish limp_shy` turns half of the fish's would-be raises
behind a limp into over-limps, which gives 68-87% raised behind. The test used
seed block 600,000,000 and 73,728 paired deals per field:

| Rule | 5 fish | 4F+1R | 3F+2R | 2F+3R | v9 live mix |
|---|---|---|---|---|---|
| Raise all | -17.3 [-24.3, -10.2] | -6.5 [-13.7, +0.7] | -0.6 [-7.6, +6.4] | +1.3 [-5.2, +7.7] | -1.1 [-5.2, +3.0] |
| Mid floors | -27.8 | -12.1 | -2.2 | -1.8 | -4.0 [-7.9, -0.1] |
| Fold all | -61.4 | -37.2 | -29.8 | -20.0 | -27.5 [-31.3, -23.8] |

The conclusion does not change.

## Limits

- The fish model's hand selection is an assumption (Chen rank preflop). It also
  assumes fish treat a limped pot like an unopened one: they raise their opening
  range behind a limp. Live no_code play in limped pots was not fitted
  separately. The limp-shy sensitivity covers one alternative.
- Regulars are v9 copies. Real regulars may punish limps differently.
- Live v9 limps were profitable on average but very noisy: by position, about
  -700 to +500 BB/100 with intervals of ±600 to ±3,000. The live sample cannot
  detect effects of this size.
- Stacks are fixed (hero 250 BB). The live range book is keyed by real names;
  the sim uses the frozen style book.

## Reproduce

Large inputs stay local. The cache is the v9 confirmation's
`playable-v64.json`, which is decision-identical to a `scripts/build_policy_cache.py
--preflop-only` cache of `base-guard.json`. The measured profiles are
`{"fish": [0.0546, 0.4374], "reg": [0.3906, 0.3527]}`.

Confirmation (tuning: `--seed $((300000000 + j*1000000)) --deals 16384` with the default arms):

```sh
R=<v9 release>/artifacts   # or artifacts/ from this commit (same content, LF line endings)
for j in 0 1 2; do
  nice -n 19 python -m scripts.no_limp_benchmark --cache runs/nolimp/playable-v64.json \
    --book $R/opponent-ranges/book-sim.json --large-open-table $R/large-open/table-train-001.json \
    --measured-profiles runs/nolimp/measured-profiles.json --deals 65536 --seed $((900000000 + j*1000000)) \
    --arms raise_all mid fold_all --verify 64 --out runs/nolimp/confirm/shard-$j.json &
done; wait
python -m scripts.summarize_no_limp runs/nolimp/confirm/shard-*.json
```

Sensitivity: `--fish limp_shy --seed 600000000 + j*1000000 --deals 24576`.
Summaries are in `artifacts/no-limp/`. The confirmation took about 15 ms per deal
on one core: 67 minutes on 3 workers at about 150 MB each.

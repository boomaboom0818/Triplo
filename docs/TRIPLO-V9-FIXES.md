# Triplo v9 fixes from live logs (2026-12-02)

Three opt-in fixes for leaks found in v9's live logs. Each has its own client flag.
With all flags off, the client builds and plays exactly as v9 does. The new code paths are not
reached, and no decision-log keys or wire payloads change.

| Flag | Fix | Verdict |
|---|---|---|
| `--guard-price-cap 0.35` | The pressure guard no longer vetoes a learned preflop continuation to a fold when call/(pot+call) < 0.35 | **Recommended.** Positive in every simulated field |
| `--threebet-discipline` (`--threebet-value-chen`, `--threebet-continue`) | Light 3-bets (Chen < 9) are kept only against leaderboard-fish openers | **Not recommended.** Negative against v9-exact regulars and neutral against styled ones. Live data also contradicts the premise |
| `--heads-up-guard` | Translates two-player hands, never leaves a turn unanswered, and leaves tables that shrink to heads-up | **Recommended.** Bug fix, covered by unit tests; simulation cannot exercise it |

## 2. Pressure guard price cap

Live, `PressureGuard.act` folded 27 learned continuations in 3,119 hands. Examples: AKo facing a
29.5 BB call into 90 BB, 88 risking 4.5 BB to win 25.5 BB, K9o risking 4.5 BB to win 30 BB. Eleven
were cheap 4-bets after hero 3-bet (prices 0.13 to 0.24), two were 5-bets, and the rest were cold calls of 3-bets
(prices 0.16 to 0.39). The defend-3-bet fallback says fold in these spots, and so does its commitment limit (0 for
Chen < 10 against any 4-bet), whatever the price. 22 of the 27 folds had price < 0.35.

`PressureGuard(price_cap=…)` keeps the learned action when the guard would fold it at a price
below the cap. A learned raise becomes a call. Postflop is untouched; v9 never runs the guard
postflop anyway. `decision` logs `guard_price_capped: true` when the cap applies.

The cap was tuned on a separate seed (4.1e9 / 4.2e9, 32,768 deals per field). Gains rose up to
0.35 and stayed flat from 0.35 to 0.50: +14.4 to +15.7 BB/100 on the live v9 mix against both regular
types. I chose the smallest cap within noise of the best, **0.35**, which keeps the veto for
expensive spots (large jams). Real regulars' jam ranges may be stronger than the simulated ones.

## 3. 3-bet discipline

The light 3-bets come from the **learned street-0 policy**, not `fish_preflop`. FishPreflop only acts when
every live opponent is a fish, and uses a top-12% range. `large_open_policy` made one. The
fix wraps the policy (`poker/threebet_discipline.py`). Against a non-fish opener, a Chen < 9 3-bet
becomes the learned row's own fold/call mixture with the raise removed. This is a deterministic draw that uses
no policy RNG. Without a learned row, it calls with top-25% hands and folds the rest. `--threebet-continue P`
also calls a 4-bet after a value 3-bet when the price is ≤ P.

Live v8+v9 data argues against the premise. Light 3-bets against **non-fish** openers made +436 BB
over 73 v9 hands and +575 BB over 65 v8 hands, counting the 4-bet folds. Two thirds of the v9 4-bet folds
(24 of the 36 that could be classified) came after 3-bets against **fish** openers, which the rule does not touch.

## 4. Heads-up hands

On OpenPoker the dealer posts the **big blind** in two-player hands, as every logged heads-up
snapshot shows. Ordering seats from the small blind therefore gives exactly the six-max embedding
of a blind-versus-blind hand after four early folds: same blinds, same preflop and postflop
order. `decision(..., heads_up=True)` and `PublicHistory(min_players=2)` accept two seated
players. When translation still fails (`KeyError`/`ValueError`/`StopIteration`), or the policy
raises anything else, the client sends `check` if it is free and `fold` otherwise (`decision_source:
safe_fallback`). It never sends nothing. With `--avoid-strong leave`, `StrongAvoider(leave_heads_up=True)`
leaves at `hand_result` or `player_left` once at most one opponent remains. It does not leave at
`table_joined`, so a filling table gets one hand. It uses the existing cooldown and buy-in checks and needs
no leaderboard.

Live v9 had 8 untranslatable two-player turns, each followed by a 45 s timeout, and v8 also had 8. `tests/test_v9_fixes.py`
replays their shapes: the dealer as the big blind, non-adjacent seats, an 'away' hero, free checks and
raised pots. The tests cover the full v9 policy stack, the history replay, the run loop with and without the flag, and
the leave rule.

## Evaluation

`scripts/v9_fix_benchmark.py` plays v9 exactly as the live client builds it: v8-fast, the frozen
`book-sim` range book, the recommended postflop guards and large-open defense at z=2. Fish are
`StickyFish(seed=7)`, as in the v9 confirmation. **Regulars are exact v9 copies** (primary), or the
confirmation's styled mix (`--regs styled`: tight 3 BB openers that 4-bet their top 12%, wide 3.5/4 BB
barrelers, and v7-fast). The inputs are the confirmation's frozen preflop cache
(`playable-v64.json`, sha256 `dc25f70b…`, built from checkpoint `d553036c…`) and measured profiles (`599dab77…`).

v9 plays each deal once, with transparent shadow layers that record whether each fix would change a hero
decision. An arm is replayed only on deals where it would fire. Otherwise its trajectory is identical, so v9's result is
copied. Every shard replays its first 8 deals for every arm without this shortcut. All 1,536 final
checks, and all tuning checks, were identical. There were 0 illegal actions.

Final results use **fresh seeds**: 4.6e9 (v9 regulars, 131,072 paired deals per field) and 4.7e9 (styled, 65,536
per field). Values are differences from exact v9 in BB/100 with 95% intervals. The historical mix is
.04/.48/.40/.08. The v9 mix (0/.178/.447/.375) counts regulars among opponents at the last table check
before each of 2,937 live v9 hands.

### v9-exact regulars (131,072 deals per field)

| Arm | 5 fish | 4 fish + 1 reg | 3 fish + 2 regs | 2 fish + 3 regs | historical mix | v9 live mix |
|---|---|---|---|---|---|---|
| pg0.35 | +2.5 [+0.1, +4.8] | +6.8 [+3.0, +10.5] | +12.6 [+7.7, +17.6] | +2.6 [-2.4, +7.7] | **+8.6 [+5.9, +11.3]** | **+7.9 [+4.9, +10.8]** |
| 3b (Chen 9) | 0 | +0.8 [-2.5, +4.1] | +0.1 [-3.9, +4.0] | -8.6 [-13.2, -4.0] | -0.3 [-2.5, +2.0] | -3.0 [-5.6, -0.5] |
| 3bv5 (Chen 5) | 0 | -0.4 [-2.1, +1.3] | -1.0 [-2.9, +0.8] | -4.2 [-6.3, -2.0] | -1.0 [-2.1, +0.2] | -2.1 [-3.3, -0.9] |
| pg0.35 + 3b | +2.5 [+0.1, +4.8] | +8.0 [+3.0, +12.9] | +12.3 [+6.0, +18.6] | -4.9 [-11.6, +1.9] | +8.5 [+5.0, +12.0] | +5.1 [+1.2, +9.0] |
| pg0.35 + 3bv5 | +2.5 [+0.1, +4.8] | +6.5 [+2.5, +10.6] | +11.5 [+6.3, +16.8] | -1.3 [-6.8, +4.2] | +7.7 [+4.8, +10.6] | +5.8 [+2.6, +9.0] |

Absolute v9 results: +277, +199, +126 and +72 BB/100 in the four fields.

### Styled regulars (65,536 deals per field)

| Arm | 5 fish | 4 fish + 1 reg | 3 fish + 2 regs | 2 fish + 3 regs | historical mix | v9 live mix |
|---|---|---|---|---|---|---|
| pg0.35 | +5.9 [+1.6, +10.2] | +4.2 [-1.1, +9.5] | +12.7 [+6.8, +18.7] | +7.8 [+0.5, +15.1] | **+8.0 [+4.5, +11.5]** | **+9.4 [+5.5, +13.3]** |
| 3b (Chen 9) | 0 | +2.4 [-1.7, +6.4] | -0.6 [-6.1, +4.9] | +2.2 [-3.8, +8.2] | +1.1 [-1.9, +4.0] | +1.0 [-2.4, +4.4] |
| 3bv5 (Chen 5) | 0 | +1.4 [-0.3, +3.1] | -0.4 [-2.9, +2.1] | +1.5 [-1.1, +4.0] | +0.6 [-0.7, +1.9] | +0.6 [-0.9, +2.1] |
| pg0.35 + 3b | +5.9 [+1.6, +10.2] | +6.6 [-0.0, +13.2] | +12.6 [+4.5, +20.7] | +10.0 [+0.5, +19.5] | +9.2 [+4.6, +13.8] | +10.6 [+5.3, +15.8] |
| pg0.35 + 3bv5 | +5.9 [+1.6, +10.2] | +5.6 [+0.1, +11.2] | +12.3 [+5.9, +18.8] | +9.3 [+1.5, +17.0] | +8.6 [+4.8, +12.4] | +10.0 [+5.8, +14.2] |

### Live-scaled estimate of the price cap

In the simulation the cap fires on 0.6-4.5% of deals, which is more than live (22 qualifying guard folds in 3,119
hands, 0.71 per 100). The simulated gain per firing deal is +2.3 BB [±0.8] with v9 regulars and +3.5
[±1.3] with styled ones. Scaled to the live firing rate, that is roughly **+1.7 to +2.5 BB/100**. The full-field
numbers above (+8 to +9) overstate it to the extent that simulated regulars 3-bet and 4-bet more often.

## Limits

- Simulated regulars are v9 copies or rule-based styles. Real regulars 4-bet differently: live v9
  folded 38 of 47 4-bets. Light 3-bets in the simulation run into v9 copies that fold often, so
  the 3-bet discipline result may misstate its live effect in either direction. The live hand data
  above supports keeping light 3-bets.
- The tuning estimate for the cap (+15) shrank to about +8 on fresh seeds, as expected after choosing among
  arms. The fresh estimate is what to quote.
- Value-continue (`vc0.33`/`vc0.40`) almost never fired in the simulation (+0.5 [-0.6, +1.6] on the tuning seed) and
  was not carried forward.
- The heads-up fix is verified only by unit tests built from logged snapshot shapes. Postflop
  heads-up order (small blind first) agrees with both the ring rule and the heads-up rule when the dealer posts the big blind. If the server
  ever behaved differently, history replay would fail validation and the policy would fall back to
  its ledger-free equity rules.

## Reproduce

```sh
# frozen inputs from the v9 confirmation (hashes above) in runs/sim/
python -m scripts.v9_fix_campaign --name tune-v9regs --seed 4100000000 --deals 32768 \
  --arms v9 pg0.15 pg0.2 pg0.25 pg0.3 pg0.35 3b 3bc0.4 vc0.33 vc0.4 --workers 3
python -m scripts.v9_fix_campaign --name tune2-v9regs --seed 4100000000 --deals 32768 \
  --arms v9 pg0.4 pg0.45 pg0.5 3bv5 3bv7 --workers 3
# same two with --regs styled --seed 4200000000 (names tune-styled, tune2-styled)
python -m scripts.v9_fix_campaign --name final-v9regs --seed 4600000000 --deals 131072 \
  --arms v9 pg0.35 3b 3bv5 pg0.35+3b pg0.35+3bv5 --workers 3
python -m scripts.v9_fix_campaign --name final-styled --seed 4700000000 --deals 65536 --regs styled \
  --arms v9 pg0.35 3b 3bv5 pg0.35+3b pg0.35+3bv5 --workers 3
python -m pytest tests/test_v9_fixes.py
```

The summaries are in `artifacts/v9-fixes/`. Raw per-deal shards stay in the ignored `runs/v9-fix/`.

## Combined test (all fixes together vs v9)

Branch `fix/v9-combined` merges `fix/v9-no-limp` into this branch; `scripts/v9_fix_benchmark.py`
gained an `nl` arm (NoLimp wrapped as the client does; a detect-only NoLimp in the shadow stack
keeps the shortcut exact). Fresh seeds 5.1e9 (v9 regulars, 131,072 paired deals per field) and
5.2e9 (styled regulars, 65,536). All shard verifications identical, 0 illegal actions.
Differences vs exact v9, BB/100 [95% CI], weighted by the v9 live table mix (0/.178/.447/.375):

| Arm | v9 regulars | styled regulars |
|---|---|---|
| all: `pg0.35+3b+nl` | +10.8 [+5.9, +15.7] | -1.8 [-8.6, +5.1] |
| `pg0.35+nl` | +13.5 [+9.3, +17.7] | +2.6 [-3.5, +8.7] |
| `pg0.35+3b` | +7.9 [+4.0, +11.9] | +0.8 [-4.4, +6.0] |
| `pg0.35` (cap only) | +11.3 [+8.3, +14.3] | +4.4 [+0.4, +8.3] |

Paired increments over the cap alone (same deals): all fixes -0.6 [-4.6, +3.4] / -6.2 [-12.0, -0.4];
`nl` +2.2 [-0.9, +5.2] / -1.8 [-6.7, +3.1] (and -6.7 / -10.6 at 5-fish tables); `3b` -3.4 [-6.1, -0.7] /
-3.6 [-7.0, -0.1]. Conclusion: the price cap is the only robust gain; adding 3-bet discipline or
no-limp does not improve on it and the full combination is worse with styled regulars. Recommended
live candidate: v9 + `--guard-price-cap 0.35 --heads-up-guard`.

    python -m scripts.v9_fix_campaign --name combined-v9regs --seed 5100000000 --deals 131072 \
        --arms v9 pg0.35+3b+nl pg0.35+nl pg0.35+3b pg0.35 --workers 3
    python -m scripts.v9_fix_campaign --name combined-styled --seed 5200000000 --deals 65536 --regs styled \
        --arms v9 pg0.35+3b+nl pg0.35+nl pg0.35+3b pg0.35 --workers 3

## Larger confirmation and the v10 choice

Fresh seed 6.1e9, v9 regulars, 524,288 paired deals per field (0 illegal actions), 8 niced workers.
BB/100 vs v9 at the v9 live mix: cap only **+10.3 ± 1.5**; cap + no-limp +7.2 ± 2.1; all
(`pg0.35+3b+nl`) +3.9 ± 2.4. Paired increments: no-limp on the cap -3.2 ± 1.5 (negative in every
field, -9.0 at 5 fish); all vs cap -6.5 ± 2.0; 3-bet discipline on cap+no-limp -3.3 ± 1.3. The styled
run (seed 6.2e9) stopped at a time limit after fish5 (cap +3.7 ± 1.3, no-limp on cap -8.3 ± 2.7) and
part of fish4_reg1; it agrees.

**Triplo v10 = v9 + `--guard-price-cap 0.35` only.** Expected live gain is smaller than simulated
(about +2 BB/100) because the guard fires less often live.

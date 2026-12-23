# Move-probability models under cheat detection

Three experiments comparing the shipped baseline (`legacy`: four phase-scored
`MoveScorer`s + phase blend + `adjust_human_prob` + `AlterMoveProbNN`) with the
direct policy nets from the research workspace, now selectable with
`Engine(prob_model=...)` (see `docs/prob-model-interface.md`):

- `policy_m11_full.pt` (M1.1: encoding v2, board planes + per-move features,
  from/to square readout)
- `policy_m2_mixed.pt` (M2: M1.1 + 4-move history planes, bullet + blitz mix)

The driver is `scripts/utilities/prob_model_eval.py` (modes `offpolicy`,
`suite`, `sim`, `summary`); raw outputs live in
`cheat_detection/runs/prob_models/` (gitignored), logs in
`logs/prob_eval_*.log`.

## 1. Off-policy replay (teacher-forced on real human games)

`cheat_detection.analyze replay` with the same 30 human game sides (2500-2800
Elo, 60+0, 1336 moves, same jobs and seeds), scored against Stockfish depth 10
and the 51,300-unit `bullet_1plus0_2300_plus` baseline.

| model | n | exact human match | bot T1 | human T1 | bot ACPL | human ACPL | bot blunder | bot EMT | outliers (of 30 units) | mean \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 1329 | 0.3597 | 0.4011 | 0.3800 | 134.1 | 147.0 | 0.0444 | 1.381 | 5 | 1.13 |
| M1.1 | 1328 | 0.3645 | 0.4044 | 0.3803 | 139.0 | 140.1 | 0.0384 | 1.400 | 5 | 1.20 |
| M2 mixed | 1329 | **0.3860** | **0.4071** | 0.3800 | 141.1 | 140.0 | 0.0436 | 1.408 | 5 | **1.10** |

By phase (exact human match; bot T1 in parentheses):

| phase | legacy | M1.1 | M2 mixed |
|---|---|---|---|
| opening | 0.388 (0.342) | 0.404 (0.392) | 0.392 (0.362) |
| middlegame | 0.374 (0.437) | 0.362 (0.423) | **0.407** (**0.431**) |
| endgame | 0.276 (0.329) | **0.333** (**0.346**) | 0.303 (0.364) |

By clock (exact match): normal 0.376 / 0.376 / **0.406**; time pressure
(<10s) 0.290 / **0.313** / 0.300.

Reading: the new policy nets pick the human move more often than the legacy
pipeline (M2 mixed +2.6pp overall, concentrated in the middlegame where most
moves are), while move quality vs Stockfish stays in the same range (ACPL
134-141 vs human 140-147; blunder rate slightly lower). Paired cognitive /
timing features barely move because those come from the engine's pacing
layer, not the probability model: `partial_corr_time_wcloss` 0.230 / 0.189 /
0.128 vs human 0.121, `calm_mistake_time_excess` 0.63 / 0.75 / 0.58 vs human
0.27 (the same mild mistake-hesitation excess the legacy engine already had).
The counterfactual bot units fail the same 5 single-account outlier tests for
all three models (timing features: `long_think_rate`, `instant_move_rate`,
`opening_transition_excess`, `movetime_mean`, `t1_rate_forced`), i.e. nothing
in the probability model changes the human-likeness verdict.

## 2. Position suite (Monte Carlo regression suite)

`cheat_detection.analyze suite` on `suites/default_bullet_60plus0.json`
(5 positions, 10 seeded draws each):

| model | regressions | winning_conversion expected | time_pressure expected | sharp_forced | quiet_equal |
|---|---:|---:|---:|---:|---:|
| legacy | 0 | 0.80 | 0.30 | 1.00 | 1.00 |
| M1.1 | 0 | 0.80 | **0.60** | 1.00 | 1.00 |
| M2 mixed | 0 | 0.75 | 0.40 | 1.00 | 1.00 |

No regressions for any model; the policy nets hit the expected best move on
the forced-tactic and quiet positions exactly like legacy, and are a bit
better on the time-pressure position (M1.1 0.60 / M2 mixed 0.40 vs legacy
0.30). Small suite, so this is a smoke check rather than a ranking.

## 3. Self-play + human-likeness report

60 simulated games per model (60+0, 6 workers, both sides the named model,
sim seeds differ per model), analysed with the standard `cheat_detection`
report against the 2500-2800 baseline, plus the single-account outlier check:

| model | units | z-flags | player outliers | persistent BF | mean \|z\| | T1 | T2 | T3 | ACPL | ACPL mid | blunder | mean EMT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 120 | 0 | 8 | 6 | 1.49 | 0.364 | 0.523 | 0.640 | 39.8 | 45.7 | 0.039 | 1.249 |
| M1.1 | 120 | 0 | 8 | 6 | 1.44 | **0.379** | **0.551** | **0.668** | 38.9 | 47.6 | **0.031** | 1.254 |
| M2 mixed | 120 | 0 | 8 | 7 | 1.44 | 0.363 | 0.536 | 0.653 | 56.4 | 71.5 | 0.033 | 1.241 |

Reading: no model trips the effect-size z-flag against the human baseline (the
mean |z| sits at ~1.44-1.49 for all three; the 8 fixed single-account
outliers are the same timing/ACPL features as before: `acpl` z ~ -3 to -4,
`emt_lag1_autocorr` z ~ -3.3 to -4.3, `corr_time_cploss` z ~ +3.3, etc.).
M1.1 matches the human T1/T2/T3 rates more closely than legacy and has the
lowest blunder rate; M2 mixed is a bit sharper (higher ACPL, slightly higher
T2/T3 than legacy in self-play). Timing features are identical to legacy by
construction: the probability model only changes *which* move is chosen (the
engine's pacing layer is untouched).

All numbers above are small-sample (120 units, 60 games): treat ~1-2pp as
noise; the consistent signal across the three experiments is that the policy
nets are at least as human-like as the legacy pipeline on move agreement
(+1-3pp exact human match off-policy, T1 0.379 vs 0.364 in self-play) with
no new cheat-detection flag.

## Reproducing

```bash
venv/bin/python scripts/utilities/prob_model_eval.py \
    --models legacy policy_m11_full.pt policy_m2_mixed.pt \
    --modes offpolicy suite sim --max-units 30 --draws 10 --games 60 \
    --workers 6 --sim-workers 6
venv/bin/python scripts/utilities/prob_model_eval.py \
    --models legacy policy_m11_full.pt policy_m2_mixed.pt --modes summary
```

Outputs: `cheat_detection/runs/prob_models/offpolicy/<model>_eval.{json,md}`,
`suite/<model>.{json,md}`, `sim/<model>_{report,outliers}.{json,md}` and
`summary.md` / `summary.json`.

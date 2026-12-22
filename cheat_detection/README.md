# cheat_detection — human-likeness diagnostic

An **offline** self-diagnostic that applies the *techniques* of Lichess's
open-source cheat detectors ([Irwin](https://github.com/clarkerubber/irwin)'s
per-move engine analysis, [Kaladin](https://github.com/lichess-org/kaladin)'s
aggregate statistics) to one question:

> How far does this bot's play sit from a real human distribution, and on which
> axes is it least human-like?

It is **comparison-based and descriptive**. It measures the bot against a human
reference corpus feature-by-feature and reports the divergence. It does not
score against, or target, any particular detector — the output is "here is where
your move-quality / timing profile differs from humans," which is a research and
tuning signal, not an evasion checklist.

## What it measures

Per move (Irwin-style, from Stockfish multi-PV analysis):
- **Move rank** among the engine's candidates; top-1/2/3 match rates.
- **Centipawn loss** and **winning-chance loss** vs. the best move.
- **Ambiguity** — how many near-equal good moves the position offered.
- **Sharpness** — win-probability spread across candidates (position criticality).

Aggregated per player (Kaladin-style distributions):
- **T1/T2/T3 engine-match rates** — the classic accuracy signal.
- **Selective accuracy** — T1 match rate split by whether the position had one
  clear best move (`ambiguity == 1`) or several near-equal candidates. Humans'
  engine agreement collapses in ambiguous positions; an engine's doesn't.
- **ACPL** overall and split by opening / middlegame / endgame.
- **Time-pressure degradation** — ACPL and blunder rate on moves played with
  under `time_pressure_secs` (default 10s) on the clock. Humans degrade
  sharply in a scramble; flat quality at 3 seconds is a strong tell.
- **Blunder rate**, mean win-chance loss.
- **Move-time** mean, std, coefficient of variation.
- **Instant-move rate**, and instant moves *in sharp positions* (a strong tell).
- **Long-think rate** — the share of moves over `long_think_secs` (default 2.0s
  = initial_time/30 for 60+0; **rescale it for another time control**). The
  slow tail, added 2026-07-28. It is a genuinely independent axis from the
  instant rate, not its mirror: across the human bands instant rate *rises*
  with rating (0.312 → 0.369) while long-think rate *falls* (0.122 → 0.088), so
  a bot can be — and this one was — deficient on both at once. Tuning against
  the fast tail alone hid the larger divergence for a full day.
- **Correlation of move time with move-loss and with position sharpness** — humans
  think longer before hard/critical moves; a flat correlation is un-human.
- **Conditioned cognitive & sequential timing priors** (added 2026-12-22):
  - `calm_mistake_time_excess`: `(emt_mistake - emt_clean) / normal_emt` in calm
    non-recapture positions (`sharpness < 0.18`); catches artificial post-hoc
    mistake hesitation where real human errors are unforced oversights.
  - `partial_corr_time_wcloss`: difficulty-controlled partial correlation of
    `(emt, wc_loss)` residualising out `sharpness`, `ambiguity == 1`, and
    `recapture_available` under normal clock.
  - `emt_lag1_autocorr`: turn-to-turn move-time autocorrelation (`ply >= 10`,
    normal clock); humans sustain multi-move calculation modes (`> 0`), whereas
    memoryless per-ply snap/hesitation coin-flips drop to `<= 0`.
  - `opening_to_mid_emt_ratio` and `opening_transition_excess`: cross-phase clock
    allocation and `(mean_emt[plies 16..23] - mean_emt[plies 8..15]) / normal_emt`,
    catching abrupt phase-boundary pacing cliffs.
  - `scramble_same_piece_rate`: fraction of time-pressure (`< initial_time/6`)
    moves continuing with the piece moved on the previous turn (physical cursor
    inertia).

See `features.py:FEATURE_KEYS` for the full, stable list.

## Inputs

- **The bot's games**: any PGN with `[%clk ...]` tags (as Lichess exports, and as
  the bot itself can log). Clocks are needed for the timing features.
- **A human baseline**: a [Lichess database dump](https://database.lichess.org)
  (standard multi-game PGN with `WhiteElo`/`BlackElo` and clocks). Filter to a
  rating band and time control matching the bot.

## Getting a human corpus

Download a monthly dump from https://database.lichess.org/#standard_games
(`.pgn.zst`). These are large (tens of GB) and mix every rating and time
control, so stream them through `fetch_corpus` to keep only games matching your
bot's band — no need to decompress to disk:

```bash
zstd -dc lichess_db_standard_rated_2024-01.pgn.zst | \
    venv/bin/python -m cheat_detection.fetch_corpus \
        --category blitz --rating 1800 2100 --max-games 4000 \
        --out cheat_detection/corpora/blitz_1800_2100.pgn
```

`--category` is one of bullet/blitz/rapid/classical (classified by
`base + 40*increment`, as Lichess does); or set `--base-min/--base-max`
explicitly. Prefer `--tc 60+0` to pin one **exact** clock — a whole category
mixes pacing (people move roughly twice as fast in 30+0 as in 60+0), which
muddies every timing feature. Both players' Elo must fall in `--rating`. Games
without clocks are dropped by default (the timing features need them).

For a smaller, targeted baseline of *specific* strong human players instead of a
random sample, the Lichess API also exports a user's games with clocks:
`https://lichess.org/api/games/user/<name>?clocks=true&rated=true&perfType=blitz`.

### Multi-band corpora (custom rating-band comparisons)

To compare the bot against *different rating populations*, fill one or more
bands in a single streaming pass with repeatable `--band MIN MAX COUNT` (MAX
`+` = unbounded; maxima are exclusive so adjacent bands don't overlap). By
default a game needs both players inside the band; with `--any-player` one is
enough — the off-band opponent is excluded later by the analysis `--rating`
filter, so the corpus is wider without polluting the baseline:

```bash
zstd -dc lichess_db_standard_rated_2026-05.pgn.zst | \
    venv/bin/python -m cheat_detection.fetch_corpus --tc 60+0 --any-player \
        --band 2300 + 30000 \
        --out cheat_detection/corpora/bullet_1plus0.pgn
```

writes one PGN per band (here `bullet_1plus0_2300_plus.pgn`). Build a baseline
per band (`--rating 2300 9999` covers an unbounded band), then report the bot
against whichever band matches the account's strength (`--baseline` on the
CLI, the baseline path field in the GUI):

```bash
venv/bin/python -m cheat_detection.analyze baseline \
    --pgn cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --rating 2300 9999 --workers 6 \
    --out cheat_detection/baselines/bullet_1plus0_2300_plus.json
```

### Pair-level unit filters (opponent rating, rating difference)

Beyond the mover's own rating band, units can be filtered by properties of the
*pairing* — on `baseline`, `report` and `run` (CLI) or the "Filters" row in
the GUI:

- `--opponent-rating MIN MAX` — count a player's game only when the opponent's
  Elo is in the band. "Both players 2600–2900" = `--rating 2600 2900
  --opponent-rating 2600 2900`.
- `--rating-diff MIN MAX` — bound (own Elo − opponent Elo). "Outrated by at
  least 200" = `--rating-diff -9999 -200`; this is mover-centric, so it covers
  the weaker player of either colour.

Since the eval cache already holds the corpus's positions, building extra
baselines with different filters costs seconds (aggregation only) — slice one
big corpus into as many comparison populations as you like. Filters are
recorded in the baseline JSON; in `run`/the GUI they apply to **both** the
human baseline and the bot's games so the two populations stay comparable.
If the named baseline exists but was built with *different* filters, it is
left untouched and a filter-tagged sibling (`<stem>__opp..._diff....json`)
is loaded or built from the corpus instead — so pointing at the main
unfiltered baseline with filters set just does the right thing.

The eval cache is keyed by FEN alone (depth/multipv live in the filename), so
it is shared across every time control, rating band, and corpus — each new
run only pays for positions never seen before, and the cache keeps growing
into a general evaluation database.

## Usage

Everything runs from the repo root with the repo venv.

### Quickest: the GUI

```bash
venv/bin/python -m cheat_detection.gui
```

See [GUI_GUIDE.md](GUI_GUIDE.md) for a full walkthrough of all tabs and how to
read the charts and flags.

Enter the bot's Lichess or Chess.com account (`site` selector, optional `since`/`until`
date slice), rating band and time control, point at a baseline (or a corpus PGN
to build one), and hit **Run diagnostic**. Analysis runs in a background thread;
progress streams to the log and the result renders as a z-score chart plus a
sortable feature table. Four additional tabs cover the full toolkit:
- **Live & History**: automatic 1-thread low-priority post-game danger monitor (synced with the Controller GUI History tab), scoring every game and rolling `X`-game pool window against the multi-factor context index `(effective_tc, berserk_mode, self_band, diff_bucket)`.
- **Simulation**: self-play or human-seeded branch rollouts (`--seed-pgn`, `--branch-ply`, `--simulate-full`), handing the finished PGN straight back to Diagnostic.
- **Sessions (Real Games)**: slice `logs/game_history.jsonl` by last N sessions, session ID, git commit SHA, site, or date, and load the report directly into the Diagnostic chart/table.
- **Off-Policy & Suite**: run teacher-forcing replay on real human games (`analyze replay`) or the fast position Monte Carlo regression suite (`analyze suite`), with one-click loading of baseline reports into Diagnostic.
- **Peers & Robustness**: side-by-side comparison of any bot/report against randomly sampled and/or specified real human accounts (from the corpus or fetched live from Lichess/Chess.com), plus Leave-One-Player-Out (LOPO) false-positive rate (FPR) robustness charts across all qualifying corpus accounts.

Click any feature row in Diagnostic to drill down into its distribution — a histogram of human per-game values overlaid with the bot's per-game values, human mean and ±2σ marked (**⟵ Overview** returns to the z-score chart). **Open report JSON...** views any previously saved diagnostic, session, or off-policy report instantly.

### One command: `run`

Fetch the bot's games, ensure a baseline exists (load or build), and report — in
a single call. This is what the GUI drives under the hood:

```bash
venv/bin/python -m cheat_detection.analyze run \
    --user JXu2019 --rating 2300 2600 --perf bullet \
    --baseline cheat_detection/baselines/bullet_1plus0_2300_plus.json \
    --corpus   cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --max-games 300 --baseline-max-games 250 \
    --out-md report.md
```

If `--baseline` exists it's loaded; otherwise it's built from `--corpus` (the
slow step) and saved. Pass `--pgn <file>` to skip the Lichess fetch and use a
local PGN. Fetched games and outputs go under `cheat_detection/runs/`.

### Just download a user's games (Lichess or Chess.com)

```bash
# Lichess (default)
venv/bin/python -m cheat_detection.analyze fetch-games \
    --user JXu2019 --perf bullet --tc 60+0 --max-games 300 --out bot.pgn

# Chess.com (public monthly archives API, no token required)
venv/bin/python -m cheat_detection.analyze fetch-games \
    --user <chesscom_user> --site chess_com --perf bullet --tc 60+0 \
    --max-games 300 --out cc_bot.pgn
```

`--tc` keeps only games at that exact clock (e.g. `60+0` matches both Lichess's
`60+0` and Chess.com's `60`). `--since` and `--until` accept ISO dates/times
(e.g. `2026-12-21`) to slice an account to a specific config/commit window. The
same flags (`--site`, `--tc`, `--since`, `--until`) work on `run`; fetched files
are cached under `runs/` per site and clock.

(For Lichess, set `LICHESS_TOKEN` in the environment to raise the API rate limit.)

### Real-game session slicing (`session`)

To evaluate real games played by the bot in specific local sessions (instead of
mixing configs across an entire account), `session` reads `logs/game_history.jsonl`,
exports the exact recorded Lichess games by ID (`POST /api/games/export/_ids`)
and/or Chess.com games by ID + archive window (with `--chesscom-user`),
auto-infers the bot's username(s) from the fetched PGNs + recorded side, and
runs the full report (plus `outlier_check` if `--dispersion` is given):

```bash
venv/bin/python -m cheat_detection.analyze session \
    --last-sessions 3 --tc 60+0 \
    --baseline cheat_detection/baselines/bullet_1plus0_2500_2800.json \
    --dispersion cheat_detection/baselines/dispersion_2500_2800.json \
    --workers 6 --threads 2
```

Use `--session <id>` (repeatable), `--since` / `--until`, or `--site {all,lichess,chess_com}`
to narrow the slice. Standalone PGN export is also available via
`venv/bin/python -m cheat_detection.fetch_session`.

### Off-policy replay on real human games (`replay`)

Instead of bot-vs-bot self-play, `replay` steps the bot (`Engine` + `SimClient`)
through real human-vs-human games using **teacher forcing** (feeding real board
histories, real clocks, and real opponent moves, then advancing with the actual
human move). It outputs:

1. **Paired human-prediction & residual tables** on identical positions: exact
   human-move match rate (overall and sliced by phase, eval regime, sharpness,
   and clock pressure), paired `bot - human` diffs on T1 match, ACPL,
   win-chance loss, blunder rate, EMT, and `corr(bot_emt, human_emt)`.
2. **Standard `cheat_detection` baseline + `outlier_check`** on the bot's
   counterfactual units, reusing the SQLite Stockfish eval cache.

```bash
venv/bin/python -m cheat_detection.analyze replay \
    --pgn cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --rating 2500 2800 --tc 60+0 --max-units 40 --workers 4 \
    --baseline cheat_detection/baselines/bullet_1plus0_2500_2800.json \
    --dispersion cheat_detection/baselines/dispersion_2500_2800.json \
    --out-jsonl cheat_detection/runs/offpolicy/replays.jsonl \
    --out-md cheat_detection/runs/offpolicy/report.md
```

Pass `--from-jsonl <replays.jsonl>` to re-analyse saved replays without
re-running the bot.

### Human-seeded branch rollouts (`simulation.run --seed-pgn`)

To test closed-loop behavior (pondering, premoves, flag scrambles) without a
move-1 self-play echo chamber, branch simulated games from real human
middlegame/endgame snapshots:

```bash
venv/bin/python -m simulation.run --games 40 --tc 60+0 --workers 4 \
    --seed-pgn cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --seed-rating 2500 2800 --branch-ply 16 36 \
    --simulate-full --out cheat_detection/runs/branch_40.pgn
```

Prefix moves are tagged `[%kind human_seed]` (with header `[BranchPly "..."]`)
and automatically skipped by `cheat_detection` so only the bot's closed-loop
continuation moves are profiled.

### Automatic post-game & historic danger audit (`auto-audit`)

Score all historic games in `logs/game_history.jsonl` (or stay watching for
newly finished games on 1 low-priority thread) against the multi-factor
context baseline index (`context_index.json`), accounting for effective clock,
Arena berserk asymmetry, rating band, and rating difference:

```bash
# Backfill unanalysed historic games and print rolling 10-game pool danger
venv/bin/python -m cheat_detection.analyze auto-audit --window 10

# Print current rolling status only (instant, no Stockfish)
venv/bin/python -m cheat_detection.analyze auto-audit --status --window 10

# Run standalone 1-thread low-priority watcher daemon
venv/bin/python -m cheat_detection.analyze auto-audit --watch
```

### Human peer comparison & LOPO metric robustness (`peers`)

To verify metric calibration (Leave-One-Player-Out held-out innocent human
false-positive rates at `|player_z| >= 2` and `>= 3`) and compare a saved report
side-by-side against `K` randomly sampled real human accounts and/or specific
named accounts (from the corpus or fetched live from Lichess / Chess.com):

```bash
venv/bin/python -m cheat_detection.analyze peers \
    --corpus cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --rating 2500 2800 --tc 60+0 --min-games 20 \
    --target-report cheat_detection/runs/audit_2026_12_21/after_sim50_report.json \
    --random-peers 5 --seed 42 --peer-users DrNykterstein RebeccaHarris \
    --out-json cheat_detection/runs/gui_peers/peer_audit.json \
    --out-md cheat_detection/runs/gui_peers/peer_audit.md
```

### Curated position Monte Carlo regression suite (`suite`)

Fast (~10s) targeted regression check running `K` independent draws per tagged
position (e.g. winning-position traps like `Bxd8` vs `Bh4`, sharp forced
tactics, quiet equal middlegames, time pressure):

```bash
venv/bin/python -m cheat_detection.analyze suite --draws 10

# Auto-build a stratified suite from a human corpus PGN:
venv/bin/python -m cheat_detection.analyze suite \
    --build-from-pgn cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
    --rating 2500 2800 --per-tag 5 --suite cheat_detection/runs/my_suite.json
```

### Manual steps

The `baseline` and `report` subcommands remain for fine control.

### 1. Build a human baseline (once per rating band)

```bash
venv/bin/python -m cheat_detection.analyze baseline \
    --pgn human_dump.pgn --rating 1800 2100 \
    --out cheat_detection/baselines/blitz_1800_2100.json \
    --max-games 3000
```

Only players whose Elo falls in `--rating` are included. `--max-games` caps how
much of the dump is analysed (analysis is the slow part). The baseline JSON
stores the mean/std of every feature across human "units" (one unit = one
player's moves in one game), plus the raw per-unit values (used by the GUI's
distribution drill-down; baselines built before this field exists still load,
falling back to a normal-fit curve).

### 2. Report the bot against that baseline

```bash
venv/bin/python -m cheat_detection.analyze report \
    --pgn my_bot_games.pgn --player my_bot_account \
    --baseline cheat_detection/baselines/blitz_1800_2100.json \
    --out-md report.md --out-json report.json
```

`--player` names the account(s) whose moves to profile (omit to profile every
player in the file). The report shows, per feature, the human mean±std, the
bot's value, and the z-score, and calls out the biggest divergences with a
plain-English explanation of each.

### Flagging mode: effect size vs. Welch t-test

Two statistics are always computed and shown per feature; `--test` (CLI) or the
**Test** dropdown (GUI) picks which one decides the ⚑ flags:

- **`effect-size`** (default): flag when
  `|z| = |bot_mean − human_mean| / human_std ≥ 2`. Sample-size independent —
  it asks "is the bot's average far outside normal human game-to-game
  variation?" A small systematic bias never flags, no matter how many games.
- **`welch`**: Welch two-sample t-test (bot games vs. baseline games, unequal
  variances); flag when the two-sided p-value < `--alpha` (default 0.05, the
  **α** field in the GUI). Sensitivity grows with sample size, so with enough
  games even small-but-real systematic differences flag. Needs ≥2 games on
  each side and a baseline that stores per-feature `n` (all do).

The Welch test treats each game as an independent observation from both
populations, so with hundreds of games expect it to flag more features than
effect-size does — statistically detectable ≠ practically distinguishable.

### Variance comparison (game-to-game consistency)

Independently of either mean test, every feature's **game-to-game spread** is
compared against the human spread with a Brown–Forsythe test (median-centred
Levene) on the per-game values, flagged (⚑v, amber in the GUI) when
p < `--alpha`. This catches a bot that matches every human *average* while
being far too consistent — or too erratic — from game to game; the report
shows the bot/human std ratio alongside the p-value. It needs the baseline's
per-game `values` (any recently built baseline has them) and ≥3 games per
side.

## Configuration

Defaults live in `config.py` (`AnalysisConfig`): Stockfish **depth 10**,
**multipv 5**, using the repo's `PATH_TO_STOCKFISH` (Stockfish 17). Override per
run with `--depth`, `--multipv`, `--threads`, `--hash`, `--min-moves`,
`--workers`.

Depth 10 was chosen after benchmarking (~24× faster than depth 18 with only
modest shifts in baseline stats). If you change depth, rebuild the baseline at
the same depth — comparing bot games analysed at one depth against a baseline
built at another skews every engine-derived feature.

## Performance & caching

Engine analysis dominates runtime. Every analysed position is cached to
`cheat_detection/cache/analysis_d<depth>_mpv<multipv>.sqlite`, keyed by FEN, so:
- re-running a report reuses cached evals instantly (no engine needed for hits);
- the bot's and the humans' games share the cache when positions overlap;
- interrupted runs resume where they left off.

The cache is SQLite in WAL mode: lookups are indexed (nothing loads the whole
cache into memory) and concurrent processes — parallel workers, or a report
running alongside a baseline build — serialise safely on row inserts. A legacy
`.json` cache with the same depth/multipv is imported into the `.sqlite`
automatically on first use; the JSON file is then unused and can be deleted.

Delete the cache file to force fresh analysis (e.g. after changing depth — though
the depth/multipv are already in the filename, so different settings don't clash).

### Parallel analysis (`--workers`)

`--workers N` (CLI on `run`/`baseline`/`report`, the **Workers** field in the
GUI, `AnalysisConfig.workers`) splits the games across N worker processes, each
with its own Stockfish — games are striped by index, so the analysed set and
the resulting units are identical to a sequential run. Total engine threads =
`workers × threads`; with the default `threads=2`, `workers ≈ cores/2` is the
sweet spot (~3.3× at 6 workers on a 16-core box for a 40-game build, better on
longer runs where startup cost amortises). Only worth it on *uncached* work —
a rerun over cached games is already instant.

Workers read and write the SQLite cache concurrently (WAL mode), committing
at every game boundary, so an interrupted parallel run loses at most one game
per worker and everything already committed is reused on the next run.

## Layout

| File | Role |
|---|---|
| `config.py` | tunables (`AnalysisConfig`) |
| `gui.py` | PyQt6 GUI (Diagnostic, Simulation, Sessions, Off-Policy & Suite, Peers & Robustness) |
| `peer_audit.py` | Leave-One-Player-Out (LOPO) FPR robustness & side-by-side human peer comparison |
| `context_index.py` | Multi-factor human baseline grid `(effective_tc, berserk_mode, self_band, diff_bucket)` + dynamic TC expander |
| `danger_score.py` | Context-conditioned per-game & rolling-window `0–100` human-likeness danger scorer |
| `auto_audit.py` | 1-thread low-priority post-game watcher daemon, batch historic auditor, and shared GUI settings |
| `orchestrate.py` | one-call pipeline: fetch → ensure baseline → report |
| `fetch_lichess.py` | download a Lichess user's games or batch-export game IDs via the API |
| `fetch_chesscom.py` | download a Chess.com user's standard games (with clocks) from public monthly archives |
| `fetch_session.py` | slice `logs/game_history.jsonl` by session/date/site and export exact real bot games |
| `offpolicy_replay.py` | off-policy teacher-forcing replay on real human games + paired move/timing residuals |
| `position_suite.py` | curated position Monte Carlo regression suite + corpus suite builder |
| `fetch_corpus.py` | filter a Lichess dump to a rating band + time control |
| `pgn_loader.py` | PGN → per-move records with elapsed move times (Lichess & Chess.com clocks) |
| `engine_analysis.py` | Stockfish multi-PV with on-disk cache |
| `features.py` | per-move + aggregate feature extraction |
| `pipeline.py` | PGN → analysis → features → per-unit vectors |
| `baseline.py` | build/load the human reference distribution |
| `report.py` | compare bot vs. baseline, render markdown/JSON |
| `analyze.py` | CLI (`run`, `fetch-games`, `session`, `replay`, `suite`, `peers`, `baseline`, `report`) |

## Notes & limitations

⚠️ **`blunder_rate` carries no information at 150 games/arm.** Two
identical-config simulation arms measured 0.0483 and 0.0396 — a gap wider than
either was from the arm they were being compared against. Its real between-seed
spread (~0.0062) is about 3.6× the binomial standard error (~0.0017), so the
binomial figure will make noise look significant; two confident conclusions
were built on it and had to be retracted (2026-07-28). Settling that feature
needs ~600 games/arm. `t1_rate`'s binomial error *is* sound — replicates agree
to 0.8 se — so it is the accuracy feature to judge on at the 150-game price.
The same caution applies to the whole ACPL family, as noted above.

- **Not** a reproduction of Lichess's actual models. Irwin's neural nets and
  Kaladin's CNN are trained on labelled Lichess data (including signals like
  window-blur events) that aren't in a PGN. This tool uses the same *feature
  ideas* but a transparent statistical comparison instead of a black-box score.
- The baseline is only as representative as the dump you feed it — match the
  rating band **and** time control to the bot for meaningful z-scores.
- A "unit" needs `--min-moves` analysed moves (default 10) to count, so very
  short games are dropped.
- Baselines built before a feature existed simply show `n/a` for it — rebuild
  the baseline (same corpus, same depth) to populate new features. Engine
  analysis is cached by FEN, so a rebuild only recomputes the aggregation, not
  the Stockfish work.

# Cheat Detection GUI Guide

Launch the GUI from the repository root:

```bash
venv/bin/python -m cheat_detection.gui
```

---

## Which tab should I use?

| Goal | Tab | What it does |
|---|---|---|
| **Monitor live post-game & rolling danger** | **Live & History** | Toggle the 1-thread low-priority post-game auto-auditor (synced with Controller GUI's History tab), set the rolling window (`10g` default), inspect per-game & rolling risk trajectories, and click any game for a 5-family danger breakdown. |
| **View a saved report** | **Diagnostic** | Pick any file from the **Recent report** dropdown at the top (or click **Open report JSON...**). |
| **Audit a live account** (Lichess or Chess.com) | **Diagnostic** | Enter the account name, pick `lichess` or `chess_com`, choose a **Baseline** preset, and click **Run diagnostic**. |
| **Audit games you just played locally** | **Sessions (Real Games)** | Reads `logs/game_history.jsonl`, slices by last N sessions or git commit SHA, exports exact games, and scores them. |
| **Test a tweak quickly (no self-play bias)** | **Off-Policy & Suite** | Run **Position Suite** (~10–20s sanity check on trapped/tactical positions) or **Off-Policy Replay** (compares bot vs. real humans on identical positions). |
| **Compare vs. real human peers & check FPR** | **Peers & Robustness** | Compare your bot side-by-side against `K` randomly sampled and/or specified real human accounts, and inspect Leave-One-Player-Out (LOPO) false-positive rates across the human corpus. |
| **Run closed-loop bot games** | **Simulation** | Runs bot-vs-bot games (from move 1, or branched from real human middlegames via **Human-seed PGN**). |
| **Quick reference inside the app** | **Guide** | Plain-English glossary and workflow cheat sheet built right into the window. |

---

## Tab-by-tab walkthrough

### 0. Live & History (Automatic Post-Game Danger Monitor)
- **1-thread low-priority Auto-Audit:** Toggling **Auto-Audit** (in either this tab or the Controller GUI's **History** tab) shares settings via `~/.config/humanchessplayer/auto_audit.json` and uses an advisory cross-process lock so at most one background Stockfish thread (`threads=1`, `64 MB` hash, `nice +10`) runs even if both GUIs are open.
- **Multi-factor context conditioning:** Each finished game is matched against `cheat_detection/baselines/context_index.json` by `(effective_tc, berserk_mode, self_band, diff_bucket)` — so a `90+0` self-berserk Arena game at `+600` Elo advantage is compared to real human `90+0` self-berserk mismatch games, not normal `180+0` peer games. With **Dynamic TC expand** enabled, unindexed time controls are streamed and indexed on demand from your local Lichess `.pgn.zst` dump.
- **Rolling Window (`10g` default, configurable):** Aggregates context-standardized residuals across the last `X` valid bot games in each `(site × account × speed)` pool onto a `0–100` danger scale (`<45` Low, `45–64` Watch, `65–81` Elevated, `82+` High) plus a low-variance consistency check.
- **Click any game row** to switch the chart from the rolling trajectory to that game's 5-family anomaly breakdown (`Accuracy`, `Scramble`, `Pacing`, `Coupling`, `Cognitive`).

### 1. Diagnostic
- **Recent report dropdown:** Automatically lists recent `*report*.json` files under `cheat_detection/runs/` (newest first). Selecting one loads it immediately — including off-policy replay JSONs.
- **Run New Diagnostic:** Only shows the essentials by default:
  - **Account + Site** (`lichess` or `chess_com`), or pick a **Local PGN** to skip downloading.
  - **Baseline** dropdown (auto-populated from `cheat_detection/baselines/`), **Speed**, **TC** (`60+0`), **Max games**, and **Workers**.
- **Advanced & Filters ▸:** Collapsed by default. Click it to reveal date slicing (`Since` / `Until`), rating-band bounds for building a new baseline, Stockfish `Depth` / `MultiPV`, flagging mode (`effect-size` vs `Welch t-test`), and opponent-Elo / Elo-diff filters.
- **Interactive chart & table:**
  - Every row is one humanness feature (`Top-1 match`, `ACPL`, `Blunder rate`, `Move-time`, `Instant-move rate`, etc.).
  - **Click any row** to switch the left panel from the z-score overview bar chart to a **distribution histogram** (blue = real humans, orange = your bot).
  - Click **⟵ Overview** to return to the z-score bar chart.

### 2. Sessions (Real Games)
- Uses `logs/game_history.jsonl` so you never mix old and new engine configs from the same account.
- Common filters:
  - **Last N sessions** (e.g. `3`)
  - **Commit SHA** (e.g. `9d8defb` — automatically stamped on every new session)
  - **Site** (`all`, `lichess`, `chess_com`; pass **Chess.com user** if exporting Chess.com sessions)
- When the run finishes, click **View in Diagnostic tab →** to inspect the chart and histograms.

### 3. Off-Policy & Suite
- **Curated Position Monte Carlo Suite:** Runs `K` independent draws on a small set of tagged real positions (e.g. winning-position traps like `Bxd8` vs `Bh4`, sharp forced tactics, quiet equal positions, time pressure). Takes ~10–20s and flags regressions if an `avoid_move` is chosen too often.
- **Off-Policy Replay:** Steps the bot through real human-vs-human games (`teacher forcing`) using the real board history and real clocks, reporting exact human-move match rate and paired `bot - human` diffs by phase, eval regime, sharpness, and clock.
  - Tip: if you already saved a `replays.jsonl`, select it in **Saved JSONL** to re-analyse instantaneously without re-running the bot.

### 4. Peers & Robustness
- **Side-by-side real human peer comparison:** Select a **Target report** (auto-populated with your recent reports) and a **Corpus PGN** (`bullet_1plus0_2300_plus.pgn` or `blitz_3plus0_2300_plus.pgn`), set **Random peers** (e.g. `6`) and/or type specific **Users** (from the corpus, or fetched live from Lichess / Chess.com when **Fetch missing live** is checked), and click **Run Peer & LOPO Audit**.
- **Instant resampling (`↻ Resample Peers`):** Once an audit is loaded, click **↻ Resample Peers** to draw a fresh random set of human accounts from the corpus instantaneously without re-reading the PGN.
- **Interactive dot-cloud & per-account drill-down:**
  - The overview chart overlays your target (`★` diamond) and each sampled/specified human peer against the grey cloud of all real corpus accounts.
  - **Click any feature row** to see the histogram of real human account averages with named vertical pins for your target and every peer.
- **Metric Robustness (LOPO FPR) view:** Switch the **View** dropdown to **Metric Robustness (LOPO FPR)** to see every metric's Leave-One-Player-Out false-positive rate (`≥2σ` and `≥3σ`) on real innocent human accounts against the nominal `5%` target.

### 5. Simulation
- Runs `simulation.run` as a stoppable background process.
- Leave **Human-seed PGN** blank for normal move-1 self-play, or point it at a human corpus PGN (e.g. `cheat_detection/corpora/bullet_1plus0_2300_plus.pgn`) to branch closed-loop games from real human middlegames (`Branch ply 16–36`).
- Check **Simulate full (no adjudication)** to play games all the way through time scrambles and endgames.
- Click **Analyze in Diagnostic tab →** when finished.

---

## How to read the numbers

- **`mean |z|` (Overview banner):** Average distance from the human mean in human standard deviations (`σ`). `< 1.0` = within normal human variation; `1.0–2.0` = noticeably distinguishable; `> 2.0` = strongly distinguishable.
- **Red rows (`|z| >= 2`):** Your bot's average sits more than 2 standard deviations away from the human band mean.
- **Amber rows (`var p < 0.05`):** Your bot's **game-to-game spread** (`σ ratio`) differs from humans — `< 1.0` means too consistent from game to game, `> 1.0` means too erratic.
- **Baseline vs. Dispersion JSON:**
  - **Baseline JSON** (`bullet_1plus0_2500_2800.json`): pooled per-game stats for a human rating band.
  - **Dispersion JSON** (`dispersion_2500_2800.json`): between-player spread across *individual* real human accounts. An innocent human averages `mean|player_z| ≈ 0.80` (not `0.0`).

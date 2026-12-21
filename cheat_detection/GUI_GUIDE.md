# Cheat Detection GUI Guide

Launch the GUI from the repository root:

```bash
venv/bin/python -m cheat_detection.gui
```

---

## Which tab should I use?

| Goal | Tab | What it does |
|---|---|---|
| **View a saved report** | **Diagnostic** | Pick any file from the **Recent report** dropdown at the top (or click **Open report JSON...**). |
| **Audit a live account** (Lichess or Chess.com) | **Diagnostic** | Enter the account name, pick `lichess` or `chess_com`, choose a **Baseline** preset, and click **Run diagnostic**. |
| **Audit games you just played locally** | **Sessions (Real Games)** | Reads `logs/game_history.jsonl`, slices by last N sessions or git commit SHA, exports exact games, and scores them. |
| **Test a tweak quickly (no self-play bias)** | **Off-Policy & Suite** | Run **Position Suite** (~10–20s sanity check on trapped/tactical positions) or **Off-Policy Replay** (compares bot vs. real humans on identical positions). |
| **Run closed-loop bot games** | **Simulation** | Runs bot-vs-bot games (from move 1, or branched from real human middlegames via **Human-seed PGN**). |
| **Quick reference inside the app** | **Guide** | Plain-English glossary and workflow cheat sheet built right into the window. |

---

## Tab-by-tab walkthrough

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

### 4. Simulation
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

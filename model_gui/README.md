# Model Explorer GUI

A PySide6 graphical interface for inspecting and visualising human move-probability models.

## Features

- **Unified ProbModel support**:
  - Automatically discovers policy-net checkpoints (`models/model_weights/policy_*.pt`), defaulting to `common.constants.PROB_MODEL` (`policy_tr_mixed_pin_e8.pt`).
  - Newer policy checkpoints run in a single forward pass with no phase split or alteration split, and display their architecture, input plane count, and history window (`4-move hist`, `8-move hist`, `prev boards`, or `no history`).
  - Also retains `Legacy (MoveScorer + Alter)` mode (revealing phase weights and alteration/mood controls only when selected) for side-by-side comparison.
- **Multi-position history support**:
  - **Play moves**: Enter SAN or UCI move sequences (e.g. `e4 e5 Nf3 Nc6 Bb5`) or double-click any predicted move in the table to play it and extend the history chain.
  - **FEN sequence**: Paste consecutive FENs (oldest to newest, one per line) to reconstruct the full move history for history-aware models (including 8-move history and previous-board models).
  - **Past Games (local history/logs)**: Browse recorded games from `logs/game_history.jsonl` or any `logs/sessions/<session>/` directory, reconstruct the full position/move sequence directly from `client.log`/`engine.log`, step through positions (or jump between bot moves with `Bot <` / `Bot >`), compare what the bot actually played against the active model's ranking, and copy any contiguous FEN sequence into the History tab.
  - **PGN navigation**: Stepping through a loaded PGN feeds the full preceding move history up to the current ply.
  - **Use History toggle**: Toggle history on/off to compare cold-position vs history-conditioned predictions.
- **Board & probability visualisation**: SVG board with top-move probability arrows, last-move highlight, single-move highlight, and position KPIs.

## Usage

```bash
venv/bin/python model_gui/run.py
```

Or launch directly with CLI options:

```bash
venv/bin/python model_gui/app.py --model policy_tr_mixed_e8.pt --moves "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"
```

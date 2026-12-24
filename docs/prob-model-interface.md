# Swappable human move-probability models

The engine asks exactly one question of its move-probability model:

```python
probs = model.predict_moves(context)   # {uci: probability}, sum 1
```

Everything that turns a position into that distribution lives behind
`engine_components/prob_models.py`: the legacy per-phase `MoveScorer` chain
(+ `adjust_human_prob` + `AlterMoveProbNN`), or a direct policy network such
as the M2 policy head from the offline research workspace. Swapping models is
one switch, not an engine edit.

## Selecting a model

`common/constants.py`:

```python
PROB_MODEL = "policy_tr_mixed_pin_e8.pt"   # default; "legacy" or any checkpoint name
```

or without editing the file:

```bash
HCP_PROB_MODEL=policy_m2_mixed.pt python main.py
```

or per engine instance:

```python
engine = Engine(prob_model="policy_m2_mixed.pt")
engine = Engine(prob_model=PolicyNetProbModel("models/model_weights/x.pt"))
engine = Engine(prob_model=MyProbModel())   # any ProbModel subclass
```

| spec | resolved model |
|---|---|
| `"legacy"` / `None` / `"baseline"` | `LegacyProbModel`: 4 `MoveScorer`s + `AlterMoveProbNN`, bit-for-bit the old path |
| `"policy_m2_mixed.pt"` (bare name or path ending `.pt`) | `PolicyNetProbModel`: one forward pass over encoding v2, `models/infer.py` |
| `"policy"` / `"policy-net"` | `PolicyNetProbModel(weights_path=...)` |
| a `ProbModel` instance | used as-is |

Weights resolution: an absolute path, a path relative to the repo root, or a
bare filename found in `models/model_weights/`.

Available policy-net checkpoints:

| checkpoint | body | input | notes |
|---|---|---|---|
| `policy_m11_full.pt` | CNN | 34 planes | M1.1, no history |
| `policy_m2_mixed.pt` | CNN | 55 planes | M2 + 4-move history, bullet+blitz mix |
| `policy_m2b_full.pt` | CNN | 79 planes | + 2 previous-board piece planes |
| `policy_m2_hist8.pt` | CNN | 75 planes | 8-move history |
| `policy_tr_mixed_pin_e8.pt` | square-token transformer + GAB (`models/chessformer.py`), pin-aware encoding v3 | 59 planes, 164 feats | **default**; MLP head, 8 epochs on the bullet+blitz mix; same `PolicyNetProbModel` path |
| `policy_tr_mixed_e8.pt` | square-token transformer + GAB (`models/chessformer.py`) | 55 planes | previous default; Chessformer-style body, MLP head, 8 epochs on the bullet+blitz mix; same `PolicyNetProbModel` path |

The transformer checkpoint carries its architecture in the checkpoint config
(`body="transformer"`, `tr_layers`, `tr_heads`, `tr_gab`), which
`models/infer.py` passes to `BoardPolicyNet`; no code branch is needed at the
call site.

## The contract (`engine_components/prob_models.py`)

`MoveContext` carries everything the engine knows about the position:

- `board`, `prev_board`, `prev_prev_board` (history; for the engine's current
  position these come from `input_info["fens"]`; for look-ahead boards such as
  pondering they are passed explicitly)
- `game_phase` (`phase_of_game`)
- `hist`: M2 move-history dicts oldest -> newest, reconstructed from the FEN
  window (or a board's own move stack) when a model needs them
- `side`, `mood`, clocks, initial times
- `stockfish_eval_cp` (side-to-move eval, mate=2500 clipped, when available)
- `mate_threat` (precomputed answer, or None -> the legacy model probes
  Stockfish itself)
- `log` (engine log adapter, or None)

A model subclasses `ProbModel` and implements `predict(context)` returning
`{uci: probability}` in board orientation. Optional hooks:

- `post_process(context, move_dic)`: second stage after `predict` (the
  legacy model runs `adjust_human_prob` + `AlterMoveProbNN` here)
- `apply_adjust = True`: the engine tempers the raw distribution with the
  legacy `adjust_human_prob` before `post_process`
- `predict_moves(context)`: the normalised, descending full path (what the
  engine consumes); `predict_many(contexts)` for batched models
- `prior_distribution(context)`: the "un-altered" distribution used by the
  winning-position human-prior tie-breaker (`compute_human_prior_adjustments`).
  Default: the same as `predict_moves`. The legacy model overrides it with
  the old `get_human_probabilities` output (blend + `adjust_human_prob`,
  before `AlterMoveProbNN`); a policy net has only one distribution, so
  `prior_distribution == predict_moves` for it.
- `distributions(context)`: returns `(final, prior)` in one model pass
  (default: one `predict_moves` call serves as both). The legacy model
  overrides it to run blend+adjust once then alter.
- `warmup()` / `close()`

Models may return a **partial** distribution over legal moves (the legacy
scorer truncates at top 100); `predict_moves` renormalises.

## Engine entry points

- `engine.get_human_move_probs(board=None, prev_board=None, prev_prev_board=None, log=True)`
  -> the full normalised distribution (the portable entry point, any model).
  For look-ahead boards, `prev_board` is the board immediately before
  `board`; history is reconstructed from the FEN window extended with the
  look-ahead board.
- `engine.get_human_move_dists(board=None, ...)` -> `(final, prior)` from one
  model pass (what `get_human_move` uses: `final` for candidate selection,
  `prior` for the human-prior tie-breaker).
- `engine.get_human_probabilities(board, game_phase, log)` -> the model's
  `prior_distribution`: legacy = exactly the old `get_human_probabilities`
  output (phase blend + adjust, before alteration); policy net = its own
  distribution (same as `get_human_move_probs`).
- `engine._alter_move_prob_nn(...)` -> `prob_model.post_process(...)`
  (AlterMoveProbNN on an already-adjusted distribution for legacy; identity
  for models with no alteration stage).
- `engine.prob_model` -> the installed model (`describe()` gives a label).
  The legacy model still exposes `.scorers` / `.alter_model` under the old
  names `engine.human_scorers` / `engine.move_prob_altering_model` on the
  legacy model object.

`get_human_move` and the ponderer (`ponder_moves`, `ponder`) both call
`get_human_move_probs`, so whichever model is installed is used everywhere
the engine needed human move probabilities.

## Adding a model

1. Train/export, e.g. a checkpoint from `~/Documents/Projects/human_move_model`
   (`models_scratch/checkpoints/*.pt` with encoding `n_planes` in its config).
2. Copy the checkpoint into `models/model_weights/` (small: ~1.5-3 MB).
3. `Engine(prob_model="<filename>.pt")` or set `PROB_MODEL`.

Checkpoint config is inferred from the plane count when the checkpoint
predates the explicit `config` dict: base 34 planes, + `5*k + 1` history
planes for k lookback moves, + `12*pb` previous-board piece planes; `blocks`
and `channels` from the state dict.

For a non-policy architecture, subclass `ProbModel` and implement
`predict(context)`; pass an instance or add a name in `build_prob_model`.

## Verified behaviour

- Legacy path equivalence: `get_human_probabilities` raw matches the old
  function exactly (0.0 max diff), full path matches old raw + `AlterMoveProbNN`
  to 1e-9 (`testing/engine_components/test_prob_models.py`).
- Engine parity harness green with the transformer default (golden snapshots re-recorded for it); a policy-net swap
  test makes a legal move through `make_move` (`testing/engine_parity`).
- Policy-net checkpoints present: `policy_tr_mixed_pin_e8.pt` (default),
  `policy_tr_mixed_e8.pt`,
  `policy_m2_mixed.pt`, `policy_m2b_full.pt`, `policy_m2_hist8.pt`,
  `policy_m11_full.pt`.

## Caveats

- The policy net does not apply `adjust_human_prob` or `AlterMoveProbNN`
  (they are encoded in the learned distribution): its output is final.
  `adjust_human_prob` was a monotone power transform, so candidate ORDER is
  unchanged; the only downstream reader of probability MAGNITUDES is
  `compute_human_prior_adjustments` (winning-position tie-breaker), whose
  log-ratio adjustments therefore differ slightly: for legacy it reads the
  old blend+adjust `get_human_probabilities`; for a policy net
  `prior_distribution` is the net's un-tempered distribution.
- The legacy `get_human_probabilities` runs a Stockfish mate-threat probe
  (`is_under_mate_threat`) and switches to the `defensive_tactics` scorer
  when it fires; the policy net has no such branch (and does not pay that
  probe). Behaviour under a mate threat differs.
- The legacy "too few human moves -> Stockfish backup" branch in
  `get_human_move` cannot fire with a policy net (it returns every legal
  move, not a top-100 truncation).
- `Engine` no longer exposes `human_scorers` / `move_prob_altering_model`
  directly; the legacy model object carries them as `scorers` / `alter_model`
  (with `human_scorers` / `move_prob_altering_model` aliases on the legacy
  model only).
- Models with history planes get move history reconstructed from the FEN
  window (up to `FEN_NO_CAP` = 8 FENs in the live client, so at most ~7 moves
  of detail; `HISTORY_LEN` is 4 or 8). A cold position (no previous FEN) has
  zero history planes, which the net saw in training for early moves.
- Legacy `get_human_probabilities` callers that pass a board which is not
  the engine's current position without `prev_board`: prev boards fall back
  to the engine's last FENs, as the old code implicitly did.
- `scripts/utilities/benchmark_machine.py` now times the installed model via
  `predict_moves` rather than poking `human_scorers["midgame"]`.
- Wall-clock per `get_human_move_probs` call on the midgame_reference
  scenario: legacy ~59 ms, policy_m2_mixed ~6.5 ms (includes the
  mate-threat probe for legacy). `get_human_move`'s `human_calc_time` is
  dominated by the 0.06 s BUFFER either way, so re-evaluation budgets are
  unaffected; a faster model mostly frees time budget for pondering.
- The parity golden snapshots are recorded against the shipped default
  (`policy_tr_mixed_pin_e8.pt`); switching `PROB_MODEL` should be accompanied by
  re-recording them (or the harness is no longer testing the shipped default).

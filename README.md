# Chess Neural Bot — starter project

A learning-focused Windows chess application. `python-chess` enforces chess rules, a PyTorch CNN learns to rank moves from PGN games, a small alpha-beta search provides a baseline opponent, and PySide6 supplies the desktop GUI.

## 1. Set up on Windows

Open PowerShell in this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked by your PowerShell policy, use the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Add training data

A tiny `data/raw/sample.pgn` with five demo games is included so you can smoke-test the parser and preprocessing flow immediately. It is **not enough to train a meaningfully strong bot**. For real training, add a larger collection of standard-chess PGN games to `data/raw/`. Use datasets whose terms allow your intended use. A PGN is a sequence of moves for complete games; a FEN is one position and is useful for testing or serializing positions.

Smoke-test the parser:

```powershell
python -m src.data.read_pgn
```

It prints up to 20 positions from `data/raw/sample.pgn`. Change the `sample.pgn` path in that file if your PGN has a different name.

## 3. Prepare the dataset

Smoke-test with the bundled games:

```powershell
python -m src.data.prepare_dataset --shard-size 5000
```

After adding a larger PGN collection, you can limit the first run:

```powershell
python -m src.data.prepare_dataset --max-games 1000 --shard-size 5000
```

After testing the pipeline, omit `--max-games` to process all games. The script writes `X_*.npy` board arrays, `y_*.npy` move labels and `z_*.npy` game-outcome targets into separate `train/` and `val/` directories. Complete games are assigned to only one split. The policy trainer uses X and y; the value trainer uses X and z.

## 4. Train the policy network

```powershell
python -m src.training.train_policy --epochs 10 --batch-size 64
```

The script chooses CUDA if PyTorch detects a supported GPU; otherwise it uses CPU. Start with `--batch-size 16` or `32` if you run out of memory. Checkpoints are saved in `checkpoints/`; the best validation-loss checkpoint is `best_policy.pt`.

The policy learns to imitate the recorded move, not to prove that the move is best. Top-1/top-5 accuracy measure imitation of the held-out PGN moves, not playing strength.

## 5. Inspect the trained policy

```powershell
python -m src.training.evaluate
```

You can inspect another position by passing a FEN:

```powershell
python -m src.training.evaluate --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

## 6. Launch the Windows app

```powershell
python -m src.gui.main
```

Choose White or Black and a level from 1–10, then click **New game**. If you choose Black, the bot makes the opening move. The GUI supports legal moves, castling, en passant, check/checkmate, and automatic draw detection through `python-chess`. Human promotion offers queen, rook, bishop, or knight. Threefold repetition and 75-move draws are automatic; the 50-move rule is a claimable draw and requires an explicit Claim Draw action.

The app remembers the last accepted side, game mode, difficulty levels, and time control between launches.

The desktop UI uses a blackened-crimson background with continuously flowing dark-red border beams and racing scarlet highlights, behind the dark heading, board, and match panels. Piece dragging is frame-smoothed, board moves use eased animation, and the analysis meter smoothly animates between evaluation scores. During final-position review, the meter reflects the actual result (full winner color or an even draw split); earlier positions retain their Stockfish evaluations.

Without `checkpoints/best_policy.pt`, the app uses a heuristic search fallback. Levels 2–4 use the trained policy when available; levels 5–10 use a progressively larger alpha-beta search guided by the policy at the root and the value network when its checkpoint is available. The handcrafted evaluator remains a baseline. These levels are configurable development settings, not calibrated Elo ratings.

## 7. Rebuild all models from new PGN data (Windows)

1. Keep your new standard-chess PGN files in `data/raw/` (subfolders are scanned too). Do not remove the source PGNs after training; they are the reproducible training input.
2. Ensure `.venv` exists and dependencies are installed as described above.
3. Double-click `TRAIN_ALL_MODELS.bat` in the project root. It prepares fresh train/validation shards, generates Phase 3 targets, then trains the policy, game-outcome value, and strategic/tactical networks from random initialization. The script does not use existing checkpoints as initial weights.

Fresh datasets are written to `data/retrained_from_scratch/` and `data/retrained_phase3_targets/`. Each run gets a unique directory under `checkpoints/training_runs/`, containing all three model checkpoints and `training_run.json`. If the normal app policy checkpoint is absent, a successfully trained policy is installed automatically at `checkpoints/phase2_policy_diverse/best_policy.pt`; an existing policy is preserved unless `--activate-policy` is explicitly supplied. To inspect the commands without training, run:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_all_models --dry-run
```

If the generated data directories already contain files, the launcher stops rather than replacing them. Choose new `--data-dir`/`--target-dir` paths or explicitly pass `--overwrite-generated-data` to rebuild only those generated directories. The value and strategic checkpoints are produced for experimentation; the desktop app continues to use its existing policy-loading behavior and does not implicitly promote experimental value models.

The app's current gameplay/UI scope is implemented, but the neural engine remains experimental and its difficulty levels are not calibrated Elo ratings. Training is not complete until you add the intended PGNs and run the pipeline; validation quality depends on dataset size and quality.

## 8. Run tests

```powershell
python -m unittest discover -s tests -v
```

## Important project limitations and next learning milestones

- Policy and value networks are implemented as separate models. Their strength depends on the size, diversity, and quality of their training targets.
- PGN game outcomes and Stockfish position evaluations are different value targets; experiments should keep their datasets and validation results distinguishable.
- The search is beam-limited for responsiveness and blends a simple material/activity evaluator with the value model when available. It is not a replacement for a mature engine.
- Tactical puzzle data, broader engine annotations, improved search, and eventually self-play/reinforcement learning remain future experiments.
- Keep the legality layer separate from the network. All bot moves are chosen from `board.legal_moves`.


## Phase 1 rules verification

`python-chess` is the authoritative standard-chess rules engine. Run:

```powershell
python -m unittest discover -s tests -p "test_rules.py" -v
python -m unittest discover -s tests -p "test_game_state.py" -v
```

The application distinguishes automatic endings (checkmate, stalemate, insufficient material, threefold repetition, and 75-move rule) from claimable 50-move draws. A 50-move draw claim may be made in the current position or by announcing a legal intended move. The bot/search receives full move history so repetition checks remain available.

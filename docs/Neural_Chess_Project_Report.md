# Neural Chess — Project Report

**Author:** AVS Sai Teja  
**Date:** December 2026  
**Platform:** Windows Desktop (PySide6 + PyTorch + python-chess)  
**Copyright:** © 2026 AVS Sai Teja. All Rights Reserved.

---

## 1. Executive Summary

**Neural Chess** is a self-contained desktop chess application featuring a custom **deep convolutional residual policy network** trained from scratch on **105,215 unique grandmaster games**, fused with a strictly color-symmetric **iterative-deepening alpha-beta search engine**. The application runs locally on both **NVIDIA CUDA GPUs** and **CPU-only Windows PCs** with automatic fallback, and includes a modern full-screen PySide6 GUI, Saved Memory with PGN import/export, chained premoves, and cached post-game **Stockfish MultiPV (Top 3)** review with interactive "what-if" exploration.

---

## 2. Technologies Used

| Layer | Technology | Role |
|---|---|---|
| **Language** | Python 3.12 | Core engine, data pipeline, training, and GUI |
| **Deep Learning** | PyTorch 2.14 (`cu126` training / CPU portable EXE) | Residual CNN policy network, training, inference |
| **Chess Rules & PGN** | `python-chess` (`chess==1.11.2`) | Legal moves, bitboards, SAN/UCI, PGN I/O, UCI engine bridge |
| **Numerical & Imaging** | NumPy, Pillow | Tensor encoding, icons, banner cropping |
| **Desktop GUI** | PySide6 (Qt 6) | Full-screen interface, SVG piece rendering, smooth animations, audio |
| **Post-Game Analysis** | Stockfish (GPLv3) | MultiPV Top 3 review & evaluation bar (post-game only) |
| **Packaging** | PyInstaller (`--onefile`) | Portable single-file `NeuralChess.exe` |

---

## 3. Board Encoding & Dataset

- **Input Representation (`src/chess_core/encoding.py`):** `(18, 8, 8)` `float32` tensor:
  - Planes `0–5`: White `P / N / B / R / Q / K`
  - Planes `6–11`: Black `P / N / B / R / Q / K`
  - Plane `12`: Side to move
  - Planes `13–16`: Castling rights (White K/Q, Black K/Q)
  - Plane `17`: En-passant target square
- **Move Action Space:** `64 × 64 × 5 = 20,480` `(from_square, to_square, promotion)` classes, masked strictly to legal moves at validation and inference.
- **Training Corpus (`final_gm_20261226`):**
  - **28 grandmaster `.pgn` files** (**76.86 MB** raw PGNs)
  - **105,215 unique accepted games** (7,246 exact duplicates removed via `blake2b-128` game hash)
  - Train/validation split assigned cleanly at the **game level** to avoid position leakage.

---

## 4. Neural Network Model & Training Results

### Policy Network (`ChessPolicyNet`) — **Active in Live Play**
- **Architecture:** `Conv2d(18→64)` → 2× `ResidualBlock(64)` → `Conv2d(64→32, 1×1)` → `Linear(2048→512)` → `Dropout(0.10)` → `Linear(512→20480)` (`44.71 MB` checkpoint).
- **Training Hardware:** `NVIDIA GeForce RTX 2050` (4 GB VRAM, `cuda:0`).
- **Dataset Prep Time:** `10m 53s`
- **Policy Training Time (20 epochs):** `5h 53m 48s`
- **Loss & Optimizer:** Legal-move masked cross-entropy (`Adam`, `lr = 3e-4`, batch size `256`).
- **Best Validation Metrics (Epoch 20/20):**
  - `val_loss = 1.8686` *(down from `2.1889` on the earlier 20k-game baseline)*
  - **Legal Top-1 Accuracy: `42.12%`** *(+6.33% over baseline `35.79%`)*
  - **Legal Top-5 Accuracy: `80.28%`** *(+9.07% over baseline `71.21%`)*
- **Contribution:** Selects the candidate move beam at the root and supplies a bounded **~1-pawn GM policy prior** so quiet openings and strategic middlegame plans follow grandmaster intuition while tactics/mates override it.

### Value & Strategic Networks (Trained During `18h 25m 56s` Pipeline — Removed)
During the full 5-stage training run (**total wall time: `18h 25m 56s`** on `cuda:0`), two additional networks were also trained from scratch alongside the Policy Network:

| Stage | Task | Wall Time | Result / Status |
|---|---|---|---|
| Stage 1/5 | Policy/value dataset preparation | `10m 53s` | Complete |
| Stage 2/5 | Strategic/tactical target generation | `12m 41s` | Removed |
| Stage 3/5 | Policy Network (20 epochs) | `5h 53m 48s` | **Active (`42.12%` Top-1 / `80.28%` Top-5)** |
| Stage 4/5 | Value Network (early stopped @ ep 6) | `3h 57m 51s` | Removed (`val_MAE = 0.6299`, `val_RMSE = 0.7587`) |
| Stage 5/5 | Strategic Multi-Task Network (early stopped @ ep 9) | `8h 10m 40s` | Removed (`val_value_MAE = 0.624968`; tactics `97%–99.4%`) |

- **What they were:**
  - **Value Network (`ChessValueNet`, `0.87 MB`):** Predicted final game outcome (`-1` loss to `+1` win) from the side-to-move perspective.
  - **Strategic Multi-Task Network (`ChessStrategicNet`, `1.89 MB`):** Shared residual trunk predicting game outcome, 5 positional balance targets (material, center control, mobility, king safety, pawn structure), and 4 binary tactical flags (`in_check`, `fork`, `pinned`, `hanging_piece`).
- **Why they were removed:**
  - Both networks' value heads were supervised using **eventual game results** (`1-0`, `0-1`, `1/2-1/2`) rather than Stockfish centipawn evaluations. Because good opening moves still get labelled `-1` in games later lost, their opening estimates were noisy — for example, both networks scored **`1. a3` (`+0.18` / `+0.29`)** higher than **`1. e4` (`+0.07` / `+0.11`)**.
  - This bias could not be corrected without retraining on engine-evaluated positions, and running extra neural forward passes at every search leaf slowed down alpha-beta search.
  - Removing them and pairing the **Policy Network** directly with our strictly color-symmetric **tapered PST + quiescence alpha-beta search** produced noticeably stronger, faster, and more natural grandmaster play.

---

## 5. Search & Evaluation Engine

To convert the policy network's grandmaster intuition into strong, balanced chess, the runtime engine (`src/chess_core/search.py` & `src/chess_core/evaluation.py`) implements:

1. **Strictly Color-Symmetric Tapered Evaluation (`evaluate_position`):**
   - Bitboard-accelerated **Michniewski piece-square tables** mirrored cleanly via `square ^ 56` (`eval(board) == -eval(board.mirror())`).
   - Bishop pair (`+32 cp`), doubled/isolated/passed pawn structure, rook open/semi-open file bonuses, and phase-weighted castled king pawn shield.
2. **Iterative-Deepening Alpha-Beta Search:**
   - **GM Policy Prior at Root:** Softmax-normalized policy logits converted to a bounded centipawn bonus (`~1 pawn` max swing), ensuring principled openings (e.g., Level 10 plays **Ruy Lopez Berlin Defense**: `1. e4 e5 2. Nf3 Nc6 3. Bb5 Nf6 4. d3 Bc5 5. Bxc6 dxc6`) while forced mates and tactics always override the prior.
   - **Bounded Quiescence Search (4 plies):** Eliminates horizon blunders on poisoned captures and promotions.
   - **Zobrist Transposition Table + Killer Moves + History Heuristic:** Fast, color-symmetric move ordering without pruning captures, promotions, or check evasions.
   - **2-Fold Repetition & 50-Move Awareness:** Prevents winning positions from shuffling into draws.

![Models and Contribution Architecture](models_architecture.png)

---

## 6. How to Use the Application

1. **Launch:** Double-click `NeuralChess.exe` (works on Windows 10/11 with or without a GPU). The app opens full-screen with a 4-second neural-network activation intro and opens Match Setup automatically.
2. **Start a Match:** Choose **Human vs AI** or **AI vs AI**, side (White/Black), difficulty (**Levels 1–10**), and time control (presets or custom `0 min + seconds`).
3. **Gameplay Controls:**
   - Drag or click pieces to move; chain **multiple premoves** during the AI's turn.
   - Right-drag for **yellow arrows** (piece-specific L-shape for knights, diagonals for bishops, etc.); left-click clears.
   - **`Board Only`** expands the board cleanly while keeping it center-aligned with a side AI commentary bubble.
4. **Saved Memory & PGN Import/Export:**
   - **`Memory`** archives every finished match, lets you load any game into review, copy PGN, export/share `.pgn`, or delete entries.
   - **`Import PGN`** loads your own `.pgn` files directly into review.
5. **Post-Game Stockfish Review:**
   - Analyses the full game once (`MultiPV = 3`), saves both evaluations and Top 3 moves inside `memory.json`, and loads instantaneously next time.
   - Click or drag pieces during review to explore **"what-if" lines** — Stockfish evaluates only the new moves live, and **`←` / `→`** reverts straight back to the original game timeline.

---

## 7. Verification & Testing

- Full automated unit & integration test suite (`python -m unittest discover -s tests`) covering rules, legal-move masking, encoding, color symmetry, quiescence anti-blunder, policy-prior override, repetition avoidance, arrow patterns, piece-cache efficiency, Saved Memory PGN round-trip, cached Stockfish analysis, terminal checkmate scoring, and `--onefile` `_MEIPASS` path resolution.

---

## 8. Licensing & Distribution

- **Includes Stockfish (GPLv3):** Full license text in `stockfish\Copying.txt`.
- **`python-chess` (GPLv3):** Source published alongside the release.
- **Original Assets & Audio:** All icons, banners, and synthesized `.wav` sounds are original/procedurally generated for Neural Chess.
- **Copyright:** © 2026 AVS Sai Teja. All Rights Reserved.

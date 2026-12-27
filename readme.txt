NEURAL CHESS — Desktop Neural Network Chess Engine
Copyright © 2026 AVS Sai Teja. All Rights Reserved.
======================================================================

OVERVIEW
--------
Neural Chess is a Windows desktop chess application powered by a custom
deep residual policy network trained from scratch in PyTorch on 105,215
unique grandmaster games, combined with a color-symmetric tapered
alpha-beta search engine (quiescence search, transposition table, killer
moves, history heuristic, repetition avoidance, and GM policy prior).

FEATURES
--------
- Play Human vs AI (Levels 1–10) or watch AI vs AI matches.
- Custom time controls (including 0 min + seconds bullet timers).
- Smooth piece movement animations, castling, capture dissolve, and
  procedurally synthesized check, checkmate, and intro audio.
- Multiple chained premoves during the AI's turn.
- Chess.com-style right-drag yellow arrows (piece-specific geometry)
  and left-click to clear.
- Board-Only focus mode with a centered board and side AI commentary
  bubble.
- Saved Memory: automatically archives played games, imports user .pgn
  files for review, and exports/shares PGNs.
- Post-game Stockfish analysis (MultiPV Top 3 moves, evaluation bar,
  cached full-game review, interactive "what-if" move exploration, and
  arrow-key revert back to the original game timeline).
- Full-screen mode (F11 to toggle, Esc to exit).

HOW TO RUN (STANDALONE EXE)
---------------------------
1. Double-click NeuralChess.exe (no Python or GPU installation required;
   works on any Windows 10/11 PC with or without an NVIDIA GPU).
2. Choose match mode (Human vs AI / AI vs AI), side, difficulty level
   (1–10), and time control.
3. Optional shortcuts:
   - F11        : Toggle full-screen mode
   - Esc        : Clear premoves / exit Board-Only / exit full-screen
   - Left/Right : Step through Move History (or revert from a what-if
                  review line back to the original game)
   - Home/End   : Jump to Move 0 or final position

HOW TO RUN FROM SOURCE
----------------------
1. Python 3.12 recommended:
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
2. Launch GUI:
   python -m src.gui.main
3. Build standalone portable EXE:
   BUILD_SINGLE_EXE.bat -BundleStockfish

LICENSE & THIRD-PARTY NOTICES
-----------------------------
Includes Stockfish (GPLv3).

- Stockfish is free software licensed under the GNU General Public
  License v3.0 (GPLv3). See stockfish\Copying.txt for the full license
  text and https://github.com/official-stockfish/Stockfish for source.
- python-chess is licensed under GPLv3 (https://github.com/niklasf/python-chess).
- PyTorch, NumPy, Pillow, and PySide6 are used under their respective
  open-source licenses (BSD / LGPLv3).
- Neural Chess source code and build instructions are published in the
  public GitHub repository "Neural Chess" by AVS Sai Teja.
- All audio effects (.wav) are procedurally synthesized in code, and all
  application artwork was generated specifically for this project.

"""Neural policy inference and chess difficulty controller."""

from pathlib import Path
import random
import threading
import time

import chess
import torch

from src.device import resolve_device, print_device_report
from src.runtime_paths import resolve_app_path
from src.chess_core.encoding import encode_board, move_to_index
from src.chess_core.game_state import automatic_outcome
from src.chess_core.search import choose_search_move
from src.model.network import ChessPolicyNet


SEARCH_SETTINGS = {
    5: (2, 8),
    6: (3, 9),
    7: (3, 10),
    8: (4, 10),
    9: (5, 11),
    10: (7, 12),
}

SELF_PLAY_SEARCH_SETTINGS = {
    1: (1, 2),
    2: (1, 3),
    3: (1, 5),
    4: (2, 6),
    5: (2, 8),
    6: (3, 9),
    7: (3, 10),
    8: (4, 10),
    9: (5, 11),
    10: (8, 12),
}


class NeuralChessBot:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
    ):
        if checkpoint_path is None:
            candidates = (
                resolve_app_path("checkpoints/phase2_policy_diverse/best_policy.pt"),
                resolve_app_path("checkpoints/phase2_policy/best_policy.pt"),
            )
            self.checkpoint_path = next(
                (candidate for candidate in candidates if candidate.is_file()),
                candidates[0],
            )
        else:
            self.checkpoint_path = resolve_app_path(checkpoint_path)

        # Serialize access to the shared model across GUI background workers.
        self._search_lock = threading.RLock()

        self.device = resolve_device(device)
        print_device_report(self.device, "Chess bot inference")

        self.model = None
        if self.checkpoint_path.exists():
            try:
                checkpoint = torch.load(
                    self.checkpoint_path,
                    map_location=self.device,
                    weights_only=True,
                )
                self.model = ChessPolicyNet().to(self.device)
                state_dict = checkpoint.get("model_state_dict", checkpoint)
                self.model.load_state_dict(state_dict)
                self.model.eval()
            except RuntimeError as exc:
                if device == "auto" and self.device.type == "cuda":
                    print(
                        f"CUDA inference unavailable ({exc}); falling back to CPU."
                    )
                    self.device = torch.device("cpu")
                    checkpoint = torch.load(
                        self.checkpoint_path,
                        map_location=self.device,
                        weights_only=True,
                    )
                    self.model = ChessPolicyNet().to(self.device)
                    state_dict = checkpoint.get("model_state_dict", checkpoint)
                    self.model.load_state_dict(state_dict)
                    self.model.eval()
                else:
                    raise

            print(f"Loaded policy model: {self.checkpoint_path}")

    @property
    def has_trained_model(self) -> bool:
        """Whether the policy model has trained weights."""
        return self.model is not None

    def _policy_scores(
        self, board: chess.Board
    ) -> dict[chess.Move, float]:
        """Return neural logits for legal moves only."""
        if self.model is None:
            return {}

        x = encode_board(board)
        input_tensor = (
            torch.from_numpy(x)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.inference_mode():
            logits = (
                self.model(input_tensor)[0]
                .detach()
                .cpu()
                .numpy()
            )

        return {
            move: float(logits[move_to_index(move)])
            for move in board.legal_moves
        }

    def choose_move(
        self,
        board: chess.Board,
        level: int = 5,
        time_limit_seconds: float | None = None,
        stop_event: threading.Event | None = None,
        self_play: bool = False,
    ) -> chess.Move | None:
        """Choose a legal move at difficulty level 1-10."""
        if stop_event is not None and stop_event.is_set():
            return None
        deadline = (
            time.monotonic() + max(0.01, float(time_limit_seconds))
            if time_limit_seconds is not None else None
        )
        with self._search_lock:
            if stop_event is not None and stop_event.is_set():
                return None
            return self._choose_move_locked(
                board, level, deadline, stop_event, self_play=self_play
            )

    def _choose_move_locked(
        self,
        board: chess.Board,
        level: int,
        deadline: float | None = None,
        stop_event: threading.Event | None = None,
        *,
        self_play: bool = False,
    ) -> chess.Move | None:
        """Implementation of choose_move; caller owns _search_lock."""
        if not 1 <= int(level) <= 10:
            raise ValueError("level must be between 1 and 10")

        if automatic_outcome(board) is not None:
            return None

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        if stop_event is not None and stop_event.is_set():
            return None

        if len(legal_moves) == 1:
            return legal_moves[0]

        level = int(level)
        if level == 1 and not self_play:
            return random.choice(legal_moves)

        policy_scores = self._policy_scores(board)
        if stop_event is not None and stop_event.is_set():
            return None

        if deadline is not None and time.monotonic() >= deadline:
            if policy_scores:
                return max(policy_scores, key=policy_scores.get)
            return legal_moves[0]

        if self_play:
            depth, width = SELF_PLAY_SEARCH_SETTINGS[level]
        elif level in (2, 3, 4):
            depth, width = {
                2: (1, 3),
                3: (1, 5),
                4: (2, 7),
            }[level]
        else:
            depth, width = SEARCH_SETTINGS[level]

        return choose_search_move(
            board,
            depth=depth,
            beam_width=width,
            root_policy_scores=policy_scores or None,
            **({"deadline": deadline} if deadline is not None else {}),
            **({"stop_event": stop_event} if stop_event is not None else {}),
        )

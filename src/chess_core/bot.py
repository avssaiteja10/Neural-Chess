"""Neural policy/value inference and chess difficulty controller."""

from pathlib import Path
import random
import threading
import time

import chess
import torch

from src.device import resolve_device, print_device_report
from src.runtime_paths import resolve_app_path
from src.chess_core.encoding import encode_board, move_to_index
from src.chess_core.search import choose_search_move
from src.model.network import ChessPolicyNet, ChessStrategicNet, ChessValueNet


SEARCH_SETTINGS = {
    5: (2, 8),
    6: (3, 9),
    7: (3, 11),
    8: (4, 12),
    9: (5, 14),
    10: (6, 16),
}

# AI-vs-AI levels all use an actual search pass. Lower levels search fewer
# branches/depths, but no longer play immediately random policy samples.
SELF_PLAY_SEARCH_SETTINGS = {
    1: (1, 4),
    2: (4, 5),
    3: (5, 7),
    4: (6, 8),
    5: (7, 10),
    6: (8, 12),
    7: (9, 14),
    8: (10, 16),
    9: (11, 18),
    10: (12, 20),
}


class NeuralChessBot:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        value_checkpoint_path: str | Path | None = None,
        device: str = "auto",
        strategic_checkpoint_path: str | Path | None = None,
    ):
        # Phase 2 is the accepted active policy. Phase 3 is experimental and
        # must never be loaded implicitly as a production value evaluator.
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

        self.value_checkpoint_path = (
            resolve_app_path(value_checkpoint_path)
            if value_checkpoint_path is not None else None
        )
        self.strategic_checkpoint_path = (
            resolve_app_path(strategic_checkpoint_path)
            if strategic_checkpoint_path is not None else None
        )

        # The GUI can have an old search still finishing after a New Game or
        # Undo action. Serialize access to the shared model and value cache so
        # two QThreads cannot mutate/use the same bot concurrently.
        self._search_lock = threading.RLock()

        self.device = resolve_device(device)
        print_device_report(self.device, "Chess bot inference")

        self.model = None
        self.value_model = None
        self.strategic_model = None
        self._value_cache = {}

        # Load the learned policy network if trained weights exist.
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

        # Prefer the Phase 3 multi-task checkpoint when available. The older
        # single-head value checkpoint remains a backward-compatible fallback.
        if (
            self.strategic_checkpoint_path is not None
            and self.strategic_checkpoint_path.exists()
        ):
            checkpoint = torch.load(
                self.strategic_checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
            self.strategic_model = ChessStrategicNet().to(self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.strategic_model.load_state_dict(state_dict, strict=True)
            self.strategic_model.eval()
            print(f"Loaded Phase 3 strategic model: {self.strategic_checkpoint_path}")
        elif (
            self.value_checkpoint_path is not None
            and self.value_checkpoint_path.exists()
        ):
            checkpoint = torch.load(
                self.value_checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
            self.value_model = ChessValueNet().to(self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.value_model.load_state_dict(state_dict, strict=True)
            self.value_model.eval()
            print(f"Loaded value model: {self.value_checkpoint_path}")

    @property
    def has_trained_model(self) -> bool:
        """Whether the policy model has trained weights."""
        return self.model is not None

    @property
    def has_value_model(self) -> bool:
        """Whether a trained single-head or Phase 3 value model is loaded."""
        return self.value_model is not None or self.strategic_model is not None

    @property
    def has_strategic_model(self) -> bool:
        """Whether the Phase 3 multi-task checkpoint is loaded."""
        return self.strategic_model is not None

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

    def _neural_value_white(
        self, board: chess.Board
    ) -> float:
        """Predict the outcome from White's perspective.

        Both the legacy value model and the Phase 3 value head predict from
        the side-to-move's perspective. Search expects White's perspective.
        """

        if self.value_model is None and self.strategic_model is None:
            return 0.0

        key = (
            board.board_fen(),
            board.turn,
            int(board.castling_rights),
            board.ep_square,
        )

        if key in self._value_cache:
            return self._value_cache[key]

        x = encode_board(board)

        input_tensor = (
            torch.from_numpy(x)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.inference_mode():
            if self.strategic_model is not None:
                value = float(
                    self.strategic_model(input_tensor)["value"].item()
                )
            else:
                value = float(self.value_model(input_tensor).item())

        # The network's value is positive for the player to move.
        if board.turn == chess.BLACK:
            value = -value

        value = max(-1.0, min(1.0, value))

        self._value_cache[key] = value
        return value

    def choose_move(
        self,
        board: chess.Board,
        level: int = 5,
        time_limit_seconds: float | None = None,
        stop_event: threading.Event | None = None,
        self_play: bool = False,
    ) -> chess.Move | None:
        """Choose a legal move at difficulty level 1-10.

        Searches are serialized because the desktop GUI reuses one bot/model
        instance across background workers.
        """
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

        # Automatic endings (checkmate, stalemate, insufficient material,
        # 75-move rule, fivefold repetition) must not produce another move.
        # Claimable draws remain a separate player action in the GUI.
        if board.is_game_over(claim_draw=False):
            return None

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        if stop_event is not None and stop_event.is_set():
            return None

        level = int(level)

        # The cache is kept for one search to limit memory use.
        self._value_cache.clear()

        if level == 1 and not self_play:
            return random.choice(legal_moves)

        policy_scores = self._policy_scores(board)
        if stop_event is not None and stop_event.is_set():
            return None

        # If inference consumed the budget, preserve the learned policy choice
        # rather than falling back to the first generator-ordered legal move.
        if deadline is not None and time.monotonic() >= deadline:
            if policy_scores:
                return max(policy_scores, key=policy_scores.get)
            return legal_moves[0]

        # In self-play each level searches with a different depth/beam width.
        # This avoids instant random moves and makes the selected AI levels
        # produce meaningfully different playing styles.
        if self_play:
            depth, width = SELF_PLAY_SEARCH_SETTINGS[level]
            value_evaluator = (
                self._neural_value_white if self.has_value_model else None
            )
            return choose_search_move(
                board,
                depth=depth,
                beam_width=width,
                root_policy_scores=policy_scores or None,
                value_evaluator=value_evaluator,
                **({"deadline": deadline} if deadline is not None else {}),
                **({"stop_event": stop_event} if stop_event is not None else {}),
            )

        # Levels 2-4 remain intentionally shallow, but now search their
        # policy-ranked candidate set instead of randomly sampling a move.
        # This improves best-move-per-second quality while preserving a clear
        # strength ramp for beginner settings.
        if level in (2, 3, 4):
            depth, width = {
                2: (1, 3),
                3: (1, 5),
                4: (2, 7),
            }[level]
            return choose_search_move(
                board,
                depth=depth,
                beam_width=width,
                root_policy_scores=policy_scores or None,
                **({"deadline": deadline} if deadline is not None else {}),
                **({"stop_event": stop_event} if stop_event is not None else {}),
            )

        depth, width = SEARCH_SETTINGS[level]

        value_evaluator = (
            self._neural_value_white
            if self.has_value_model
            else None
        )

        return choose_search_move(
            board,
            depth=depth,
            beam_width=width,
            root_policy_scores=policy_scores or None,
            value_evaluator=value_evaluator,
            **({"deadline": deadline} if deadline is not None else {}),
            **({"stop_event": stop_event} if stop_event is not None else {}),
        )
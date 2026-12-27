"""Saved-game memory: archive finished games and export/share PGN."""

from __future__ import annotations

import io
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from src.runtime_paths import resolve_app_path


def build_game_pgn(
    board: chess.Board,
    *,
    mode: str,
    human_color: chess.Color,
    level: int,
    ai_levels: dict,
    actual_winner: chess.Color | None,
    actual_draw: bool,
    reason: str,
    time_control_label: str,
    timestamp: datetime | None = None,
) -> str:
    stamp = timestamp or datetime.now()
    game = chess.pgn.Game()
    if mode == "ai_vs_ai":
        white = f"Neural Chess AI (Level {ai_levels.get(chess.WHITE, level)})"
        black = f"Neural Chess AI (Level {ai_levels.get(chess.BLACK, level)})"
    elif human_color == chess.WHITE:
        white, black = "Human", f"Neural Chess (Level {level})"
    else:
        white, black = f"Neural Chess (Level {level})", "Human"
    if actual_draw:
        result = "1/2-1/2"
    elif actual_winner == chess.WHITE:
        result = "1-0"
    elif actual_winner == chess.BLACK:
        result = "0-1"
    else:
        result = "*"
    game.headers["Event"] = "Neural Chess Match"
    game.headers["Site"] = "Neural Chess Desktop"
    game.headers["Date"] = stamp.strftime("%Y.%m.%d")
    game.headers["Round"] = "-"
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    game.headers["TimeControl"] = time_control_label or "-"
    game.headers["Termination"] = reason or "Normal"
    game.headers["Mode"] = "AI vs AI" if mode == "ai_vs_ai" else "Human vs AI"
    replay = chess.Board()
    node = game
    for move in board.move_stack:
        node = node.add_variation(move)
        replay.push(move)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter) + "\n"


class GameMemoryStore:
    """JSON memory of played games with PGN export."""

    def __init__(self, memory_path: Path | None = None):
        self.memory_path = Path(memory_path) if memory_path else resolve_app_path("data/played_games/memory.json")

    def _read(self) -> list[dict]:
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def _write(self, records: list[dict]) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.memory_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records, indent=2), encoding="utf-8")
        os.replace(tmp, self.memory_path)

    def save_game(
        self,
        board: chess.Board,
        *,
        mode: str,
        human_color: chess.Color,
        level: int,
        ai_levels: dict,
        actual_winner: chess.Color | None,
        actual_draw: bool,
        reason: str,
        time_control_label: str,
    ) -> dict | None:
        if not board.move_stack:
            return None
        now = datetime.now()
        pgn = build_game_pgn(
            board, mode=mode, human_color=human_color, level=level, ai_levels=ai_levels,
            actual_winner=actual_winner, actual_draw=actual_draw, reason=reason,
            time_control_label=time_control_label, timestamp=now,
        )
        game = chess.pgn.read_game(io.StringIO(pgn))
        headers = game.headers if game else {}
        record = {
            "id": uuid.uuid4().hex[:12],
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": headers.get("Mode", ""),
            "white": headers.get("White", ""),
            "black": headers.get("Black", ""),
            "result": headers.get("Result", "*"),
            "moves": len(board.move_stack),
            "moves_uci": [m.uci() for m in board.move_stack],
            "pgn": pgn,
        }
        records = self._read()
        records.insert(0, record)
        self._write(records)
        return record

    def list_games(self) -> list[dict]:
        return self._read()

    def delete_game(self, game_id: str) -> bool:
        records = self._read()
        kept = [r for r in records if r.get("id") != game_id]
        if len(kept) == len(records):
            return False
        self._write(kept)
        return True

    def import_pgn_file(self, pgn_path: Path, max_games: int = 200) -> list[dict]:
        """Import games from a user-selected .pgn file into Saved Memory only."""
        path = Path(pgn_path)
        if not path.is_file():
            return []
        imported: list[dict] = []
        now = datetime.now()
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            while len(imported) < max_games:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                moves = list(game.mainline_moves())
                if not moves:
                    continue
                pgn_text = game.accept(exporter) + "\n"
                headers = game.headers
                date_str = str(headers.get("Date", "")).replace(".", "-").strip()
                if not date_str or "?" in date_str:
                    date_str = now.strftime("%Y-%m-%d %H:%M:%S")
                imported.append({
                    "id": uuid.uuid4().hex[:12],
                    "timestamp": date_str,
                    "mode": "Imported PGN",
                    "white": headers.get("White", "White"),
                    "black": headers.get("Black", "Black"),
                    "result": headers.get("Result", "*"),
                    "moves": len(moves),
                    "moves_uci": [m.uci() for m in moves],
                    "pgn": pgn_text,
                })
        if imported:
            records = self._read()
            self._write(imported + records)
        return imported

    @staticmethod
    def _record_moves_uci(record: dict) -> list[str]:
        existing = record.get("moves_uci")
        if isinstance(existing, list) and existing:
            return [str(u) for u in existing]
        pgn_text = str(record.get("pgn", ""))
        if not pgn_text:
            return []
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            return []
        return [m.uci() for m in game.mainline_moves()]

    def save_analysis_for_moves(
        self,
        moves_uci: list[str],
        scores: list[int],
        top_moves_by_ply: list[list[dict]],
    ) -> bool:
        """Persist full-game Stockfish scores & top-3 lines onto matching game records."""
        if not moves_uci or len(scores) != len(moves_uci) + 1:
            return False
        target = [str(u) for u in moves_uci]
        records = self._read()
        updated = False
        payload = {
            "scores": [int(s) for s in scores],
            "top_moves_by_ply": list(top_moves_by_ply),
        }
        for rec in records:
            if self._record_moves_uci(rec) == target:
                rec["moves_uci"] = target
                rec["analysis"] = payload
                updated = True
        if updated:
            self._write(records)
        return updated

    def get_analysis_for_moves(self, moves_uci: list[str]) -> dict | None:
        """Return cached Stockfish analysis for a game's exact UCI move list, if any."""
        if not moves_uci:
            return None
        target = [str(u) for u in moves_uci]
        for rec in self._read():
            if self._record_moves_uci(rec) == target:
                analysis = rec.get("analysis")
                if (
                    isinstance(analysis, dict)
                    and isinstance(analysis.get("scores"), list)
                    and len(analysis["scores"]) == len(target) + 1
                ):
                    return {
                        "scores": [int(s) for s in analysis["scores"]],
                        "top_moves_by_ply": list(analysis.get("top_moves_by_ply") or []),
                    }
        return None

    @staticmethod
    def export_pgn(record: dict, target_path: Path) -> None:
        Path(target_path).write_text(str(record.get("pgn", "")), encoding="utf-8")

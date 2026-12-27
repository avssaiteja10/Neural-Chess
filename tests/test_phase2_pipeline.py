"""Phase 2 tests for historical PGN preparation and move-policy encoding."""

import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from src.chess_core.encoding import (
    INPUT_PLANES,
    NUM_MOVE_CLASSES,
    decode_board,
    encode_board,
    move_to_index,
    index_to_move,
)
from src.data.prepare_dataset import prepare_dataset
from src.training.train_policy import (
    ShardedChessDataset,
    legal_policy_accuracy,
)


def make_game(sans, result="1-0"):
    game = chess.pgn.Game()
    game.headers["Event"] = "Phase 2 unit test"
    game.headers["Result"] = result
    board = game.board()
    node = game
    for san in sans:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return game


def write_games(path: Path, games):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for game in games:
            exporter = chess.pgn.StringExporter(
                headers=True, variations=False, comments=False
            )
            handle.write(game.accept(exporter))
            handle.write("\n\n")


class EncodingRoundTripTests(unittest.TestCase):
    def assert_legal_moves_preserved(self, board):
        restored = decode_board(encode_board(board))
        self.assertEqual(
            {move.uci() for move in board.legal_moves},
            {move.uci() for move in restored.legal_moves},
        )

    def test_starting_position_round_trip(self):
        board = chess.Board()
        encoded = encode_board(board)
        self.assertEqual(encoded.shape, (INPUT_PLANES, 8, 8))
        restored = decode_board(encoded)
        self.assertEqual(restored.board_fen(), board.board_fen())
        self.assert_legal_moves_preserved(board)

    def test_castling_rights_round_trip(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        restored = decode_board(encode_board(board))
        self.assertEqual(
            {m.uci() for m in board.legal_moves},
            {m.uci() for m in restored.legal_moves},
        )
        self.assertTrue(restored.has_kingside_castling_rights(chess.WHITE))
        self.assertTrue(restored.has_queenside_castling_rights(chess.BLACK))

    def test_en_passant_right_round_trip(self):
        board = chess.Board()
        for san in ("e4", "a6", "e5", "d5"):
            board.push_san(san)
        self.assertEqual(board.ep_square, chess.D6)
        self.assert_legal_moves_preserved(board)

    def test_move_index_round_trip(self):
        board = chess.Board()
        for move in board.legal_moves:
            index = move_to_index(move)
            self.assertTrue(0 <= index < NUM_MOVE_CLASSES)
            self.assertEqual(index_to_move(index), move)

    def test_all_promotion_classes_round_trip(self):
        for promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            move = chess.Move(chess.A7, chess.A8, promotion=promotion)
            self.assertEqual(index_to_move(move_to_index(move)), move)

    def test_invalid_encoded_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_board(np.zeros((12, 8, 8), dtype=np.float32))


class PgnPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "raw"
        self.output_dir = self.root / "processed"

    def tearDown(self):
        self.temp.cleanup()

    def _games(self):
        return [
            make_game(["e4", "e5", "Nf3", "Nc6"], "1-0"),
            make_game(["d4", "d5", "c4", "e6"], "0-1"),
            make_game(["Nf3", "d5", "g3", "c5"], "1/2-1/2"),
        ]

    def test_recursive_pgn_discovery_and_game_level_split(self):
        write_games(self.input_dir / "nested" / "games.pgn", self._games())
        manifest = prepare_dataset(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            validation_fraction=0.25,
            shard_size=3,
            seed=42,
        )

        self.assertEqual(manifest["accepted_games"], 3)
        self.assertEqual(manifest["train_games"] + manifest["validation_games"], 3)
        self.assertGreater(manifest["train_positions"], 0)
        self.assertGreater(manifest["validation_positions"], 0)
        self.assertTrue((self.output_dir / "manifest.json").is_file())
        self.assertEqual(len(manifest["games"]), manifest["accepted_games"])
        self.assertEqual(len({game["game_id"] for game in manifest["games"]}), manifest["accepted_games"])
        self.assertEqual(
            sum(game["split"] == "train" for game in manifest["games"]),
            manifest["train_games"],
        )
        self.assertEqual(
            sum(game["split"] == "val" for game in manifest["games"]),
            manifest["validation_games"],
        )

        train = ShardedChessDataset(self.output_dir / "train")
        val = ShardedChessDataset(self.output_dir / "val")
        self.assertEqual(len(train), manifest["train_positions"])
        self.assertEqual(len(val), manifest["validation_positions"])

    def test_manifest_only_writes_stable_game_split_map_without_position_shards(self):
        game_a = make_game(["e4", "e5", "Nf3", "Nc6"], "1-0")
        game_b = make_game(["d4", "d5", "c4", "e6"], "0-1")
        game_c = make_game(["c4", "e5", "Nc3", "Nf6"], "1/2-1/2")
        write_games(self.input_dir / "games.pgn", [game_a, game_b, game_c])

        manifest = prepare_dataset(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            validation_fraction=0.34,
            shard_size=100,
            seed=19,
            manifest_only=True,
        )

        self.assertTrue(manifest["manifest_only"])
        self.assertEqual(len(manifest["games"]), manifest["accepted_games"])
        self.assertTrue((self.output_dir / "manifest.json").is_file())
        self.assertFalse(list(self.output_dir.rglob("X_*.npy")))
        self.assertFalse(list(self.output_dir.rglob("y_*.npy")))
        self.assertEqual(
            manifest["train_games"] + manifest["validation_games"],
            manifest["accepted_games"],
        )

    def test_duplicate_games_are_skipped(self):
        game_a = make_game(["e4", "e5", "Nf3", "Nc6"], "1-0")
        game_b = make_game(["d4", "d5", "c4", "e6"], "0-1")
        write_games(self.input_dir / "a.pgn", [game_a])
        write_games(self.input_dir / "b.pgn", [game_b, game_a])
        manifest = prepare_dataset(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            validation_fraction=0.5,
            shard_size=100,
        )
        self.assertEqual(manifest["parsed_games"], 3)
        self.assertEqual(manifest["accepted_games"], 2)
        self.assertEqual(manifest["duplicate_games_skipped"], 1)

    def test_existing_output_is_not_replaced_without_overwrite(self):
        write_games(self.input_dir / "games.pgn", self._games())
        self.output_dir.mkdir(parents=True)
        marker = self.output_dir / "keep.txt"
        marker.write_text("preserve", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            prepare_dataset(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                validation_fraction=0.25,
            )
        self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_unknown_result_game_is_skipped_for_phase2_compatibility(self):
        known_a = make_game(["e4", "e5", "Nf3"], "1-0")
        known_b = make_game(["d4", "d5", "c4"], "0-1")
        unknown = make_game(["Nf3", "d5", "g3"], "*")
        write_games(self.input_dir / "games.pgn", [known_a, known_b, unknown])
        manifest = prepare_dataset(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            validation_fraction=0.5,
        )
        self.assertEqual(manifest["parsed_games"], 3)
        self.assertEqual(manifest["accepted_games"], 2)

        self.assertEqual(
            manifest["skipped_games_by_reason"]["unknown_result"], 1
        )


class LegalPolicyMetricTests(unittest.TestCase):
    def test_accuracy_ranks_only_legal_moves(self):
        board = chess.Board()
        feature = torch.from_numpy(encode_board(board)).unsqueeze(0)
        legal_moves = list(board.legal_moves)
        target_move = chess.Move.from_uci("e2e4")
        target = move_to_index(target_move)
        logits = torch.zeros((1, NUM_MOVE_CLASSES), dtype=torch.float32)
        logits[0, target] = 5.0
        # Give a very high score to an illegal class; it must not affect legal accuracy.
        illegal = move_to_index(chess.Move.from_uci("e2e5"))
        self.assertNotIn(chess.Move.from_uci("e2e5"), legal_moves)
        logits[0, illegal] = 100.0

        top1, top5, count = legal_policy_accuracy(
            logits, feature, torch.tensor([target]), top_k=5
        )
        self.assertEqual((top1, top5, count), (1, 1, 1))

    def test_illegal_target_is_rejected(self):
        board = chess.Board()
        feature = torch.from_numpy(encode_board(board)).unsqueeze(0)
        illegal_target = move_to_index(chess.Move.from_uci("e2e5"))
        logits = torch.zeros((1, NUM_MOVE_CLASSES), dtype=torch.float32)
        with self.assertRaises(ValueError):
            legal_policy_accuracy(
                logits, feature, torch.tensor([illegal_target])
            )


class DecodeBoardParityTests(unittest.TestCase):
    def test_complex_positions_round_trip_exactly(self):
        fens = [
            "r3k2r/pPp2ppp/8/3pP3/8/8/PP3PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
            "8/P6k/8/8/8/8/p6K/8 w - - 0 1",
            "rnbq1bnr/pppPkppp/8/4p3/8/8/PPPP1PPP/RNBQKBNR w KQ - 1 5",
        ]
        for fen in fens:
            board = chess.Board(fen)
            restored = decode_board(encode_board(board))
            self.assertEqual(restored.board_fen(), board.board_fen(), fen)
            self.assertEqual(restored.turn, board.turn, fen)
            self.assertEqual(restored.castling_rights, board.castling_rights, fen)
            self.assertEqual(restored.ep_square, board.ep_square, fen)
            self.assertEqual(
                {m.uci() for m in restored.legal_moves},
                {m.uci() for m in board.legal_moves},
                fen,
            )

    def test_overlapping_pieces_are_rejected(self):
        encoded = encode_board(chess.Board())
        encoded[6, 0, 0] = 1.0  # black pawn on a1 where a white rook is
        with self.assertRaises(ValueError):
            decode_board(encoded)

    def test_non_constant_side_and_castling_planes_are_rejected(self):
        encoded = encode_board(chess.Board())
        encoded[12, 0, 0] = 0.0
        with self.assertRaises(ValueError):
            decode_board(encoded)
        encoded = encode_board(chess.Board())
        encoded[13, 3, 3] = 0.0
        with self.assertRaises(ValueError):
            decode_board(encoded)


class BatchedLegalAccuracyTests(unittest.TestCase):
    def test_multi_row_batch_and_fewer_legal_moves_than_top_k(self):
        start = chess.Board()
        # White king in check; only one legal reply (Kxb2).
        check = chess.Board("k7/8/8/8/8/8/1q6/K7 w - - 0 1")
        self.assertLess(len(list(check.legal_moves)), 5)

        features = torch.from_numpy(
            np.stack([encode_board(start), encode_board(check)])
        )
        legal_check = list(check.legal_moves)
        labels = torch.tensor(
            [
                move_to_index(chess.Move.from_uci("e2e4")),
                move_to_index(legal_check[0]),
            ]
        )
        logits = torch.zeros((2, NUM_MOVE_CLASSES), dtype=torch.float32)
        logits[0, labels[0]] = 3.0
        logits[1, labels[1]] = 3.0
        # Huge illegal logits must never win.
        logits[0, move_to_index(chess.Move.from_uci("e2e5"))] = 100.0
        logits[1, move_to_index(chess.Move.from_uci("a1h8"))] = 100.0

        top1, top5, count = legal_policy_accuracy(logits, features, labels, top_k=5)
        self.assertEqual((top1, top5, count), (2, 2, 2))

    def test_empty_legal_mask_row_is_rejected(self):
        features = torch.from_numpy(encode_board(chess.Board())).unsqueeze(0)
        logits = torch.zeros((1, NUM_MOVE_CLASSES), dtype=torch.float32)
        mask = torch.zeros((1, NUM_MOVE_CLASSES), dtype=torch.bool)
        with self.assertRaises(ValueError):
            legal_policy_accuracy(
                logits, features, torch.tensor([0]), legal_mask=mask
            )


if __name__ == "__main__":
    unittest.main()

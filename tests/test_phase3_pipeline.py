"""Phase 3 target generation, dataset alignment and multi-task model tests."""

import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from src.chess_core.encoding import encode_board
from src.chess_core.strategic_targets import (
    STRATEGY_TARGET_NAMES,
    TACTIC_TARGET_NAMES,
    generate_strategic_targets,
)
from src.data.prepare_phase3_targets import prepare_phase3_targets
from src.model.network import ChessStrategicNet
from src.chess_core.bot import NeuralChessBot
from src.training.train_strategic import ShardedStrategicDataset


class StrategicTargetTests(unittest.TestCase):
    def test_starting_position_is_balanced(self):
        strategic, tactical = generate_strategic_targets(chess.Board())
        self.assertEqual(strategic.shape, (len(STRATEGY_TARGET_NAMES),))
        self.assertEqual(tactical.shape, (len(TACTIC_TARGET_NAMES),))
        np.testing.assert_allclose(strategic, np.zeros(5), atol=1e-6)
        np.testing.assert_array_equal(tactical, np.zeros(4))

    def test_material_target_uses_side_to_move_perspective(self):
        white_to_move = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
        black_to_move = chess.Board("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")

        white_targets, _ = generate_strategic_targets(white_to_move)
        black_targets, _ = generate_strategic_targets(black_to_move)

        self.assertGreater(white_targets[0], 0.0)
        self.assertLess(black_targets[0], 0.0)

    def test_all_targets_are_in_expected_ranges(self):
        board = chess.Board()
        for san in ("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4"):
            board.push_san(san)
        strategic, tactical = generate_strategic_targets(board)
        self.assertTrue(np.all(np.isfinite(strategic)))
        self.assertTrue(np.all(strategic >= -1.0) and np.all(strategic <= 1.0))
        self.assertTrue(np.all((tactical == 0.0) | (tactical == 1.0)))


class Phase3PipelineTests(unittest.TestCase):

    def test_target_preparation_and_dataset_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "phase2"
            target_root = root / "phase3_targets"

            for split in ("train", "val"):
                split_dir = data_root / split
                split_dir.mkdir(parents=True)

                board = chess.Board()
                x = np.stack([encode_board(board)]).astype(np.uint8)

                np.save(
                    split_dir / "X_00000.npy",
                    x,
                    allow_pickle=False,
                )
                np.save(
                    split_dir / "z_00000.npy",
                    np.asarray([0.0], dtype=np.float32),
                    allow_pickle=False,
                )

            manifest = prepare_phase3_targets(data_root, target_root)

            self.assertEqual(manifest["train_positions"], 1)
            self.assertEqual(manifest["validation_positions"], 1)

            dataset = ShardedStrategicDataset(
                data_root / "train",
                target_root / "train",
            )

            try:
                self.assertEqual(len(dataset), 1)
                self.assertEqual(len(dataset.x_shards), 1)
                self.assertEqual(len(dataset.z_shards), 1)
                self.assertEqual(len(dataset.s_shards), 1)
                self.assertEqual(len(dataset.t_shards), 1)

                features, value, strategy, tactics = dataset[0]

                self.assertEqual(tuple(features.shape), (18, 8, 8))
                self.assertEqual(value.item(), 0.0)
                self.assertEqual(tuple(strategy.shape), (5,))
                self.assertEqual(tuple(tactics.shape), (4,))

            finally:
                dataset.close()



    def test_bot_loads_phase3_checkpoint_and_uses_value_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "best_strategic.pt"
            model = ChessStrategicNet()
            torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)

            bot = NeuralChessBot(
                checkpoint_path=Path(temporary) / "missing_policy.pt",
                value_checkpoint_path=Path(temporary) / "missing_value.pt",
                device="cpu",
                strategic_checkpoint_path=checkpoint_path,
            )
            self.assertTrue(bot.has_strategic_model)
            self.assertTrue(bot.has_value_model)
            prediction = bot._neural_value_white(chess.Board())
            self.assertTrue(-1.0 <= prediction <= 1.0)

    def test_multi_task_model_output_contract(self):
        model = ChessStrategicNet().eval()
        sample = torch.zeros((2, 18, 8, 8), dtype=torch.float32)
        with torch.inference_mode():
            output = model(sample)

        self.assertEqual(set(output), {"value", "strategy", "tactics"})
        self.assertEqual(tuple(output["value"].shape), (2,))
        self.assertEqual(tuple(output["strategy"].shape), (2, 5))
        self.assertEqual(tuple(output["tactics"].shape), (2, 4))
        self.assertTrue(torch.all(output["value"].abs() <= 1.0).item())
        self.assertTrue(torch.all(output["strategy"].abs() <= 1.0).item())
        self.assertTrue(torch.isfinite(output["tactics"]).all().item())


if __name__ == "__main__":
    unittest.main()

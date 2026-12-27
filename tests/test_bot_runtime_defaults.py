"""Regression tests for production checkpoint selection."""

from pathlib import Path
import unittest
from unittest.mock import patch

from src.chess_core.bot import NeuralChessBot
from src.runtime_paths import app_root, resolve_app_path


class RuntimePathTests(unittest.TestCase):
    def test_relative_paths_resolve_under_project_root(self):
        resolved = resolve_app_path("checkpoints/phase2_policy_diverse/best_policy.pt")
        self.assertEqual(
            resolved,
            (app_root() / "checkpoints/phase2_policy_diverse/best_policy.pt").resolve(),
        )


class BotDefaultCheckpointTests(unittest.TestCase):
    def test_default_policy_points_to_accepted_phase2_checkpoint(self):
        # Keep this test independent of the presence of local model files.
        with patch.object(Path, "is_file", return_value=False), patch.object(
            Path, "exists", return_value=False
        ):
            bot = NeuralChessBot(device="cpu")

        self.assertEqual(
            bot.checkpoint_path,
            resolve_app_path("checkpoints/phase2_policy_diverse/best_policy.pt"),
        )
        self.assertFalse(bot.has_trained_model)

    def test_experimental_phase3_model_is_not_loaded_implicitly(self):
        with patch.object(Path, "is_file", return_value=False), patch.object(
            Path, "exists", return_value=False
        ):
            bot = NeuralChessBot(device="cpu")

        self.assertFalse(bot.has_value_model)
        self.assertFalse(bot.has_strategic_model)


if __name__ == "__main__":
    unittest.main()

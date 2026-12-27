import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.training.train_all_models import (
    _install_policy,
    build_training_plan,
    run_pipeline,
)


class TrainAllModelsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.raw_dir = root / "raw"
        self.data_dir = root / "processed"
        self.target_dir = root / "targets"
        self.runs_dir = root / "runs"
        self.raw_dir.mkdir()
        (self.raw_dir / "games.pgn").write_text(
            '[Event "test"]\n[Result "1-0"]\n\n1. e4 1-0\n',
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def plan(self):
        return build_training_plan(
            "python",
            self.raw_dir,
            self.data_dir,
            self.target_dir,
            self.runs_dir / "test-run",
            device="auto",
            policy_epochs=3,
            value_epochs=2,
            strategic_epochs=4,
            policy_batch_size=16,
            value_batch_size=32,
            strategic_batch_size=32,
            overwrite_generated_data=False,
        )

    def test_plan_trains_three_models_without_loading_existing_checkpoints(self):
        plan = self.plan()
        self.assertEqual(len(plan), 5)
        self.assertIn("src.training.train_policy", plan[2][1])
        self.assertIn("src.training.train_value", plan[3][1])
        self.assertIn("src.training.train_strategic", plan[4][1])
        self.assertNotIn("--init-checkpoint", plan[2][1])
        self.assertNotIn("--init-checkpoint", plan[3][1])
        self.assertNotIn("--init-value-checkpoint", plan[4][1])

    def test_policy_install_preserves_existing_model_without_permission(self):
        root = Path(self.temp_dir.name)
        source = root / "new-policy.pt"
        destination = root / "active-policy.pt"
        source.write_bytes(b"new weights")
        destination.write_bytes(b"old weights")

        installed = _install_policy(source, destination, replace=False)

        self.assertFalse(installed)
        self.assertEqual(destination.read_bytes(), b"old weights")

    def test_policy_install_replaces_only_when_requested(self):
        root = Path(self.temp_dir.name)
        source = root / "new-policy.pt"
        destination = root / "active-policy.pt"
        source.write_bytes(b"new weights")
        destination.write_bytes(b"old weights")

        installed = _install_policy(source, destination, replace=True)

        self.assertTrue(installed)
        self.assertEqual(destination.read_bytes(), b"new weights")

    def test_pipeline_records_completed_stages_and_activates_missing_policy(self):
        root = Path(self.temp_dir.name)
        run_id = "fresh-run"
        expected_policy = self.runs_dir / run_id / "policy" / "best_policy.pt"
        active_policy = root / "active" / "best_policy.pt"

        def fake_run(command, *, cwd, check):
            self.assertTrue(check)
            if command[2] == "src.training.train_policy":
                expected_policy.parent.mkdir(parents=True)
                expected_policy.write_bytes(b"trained policy")

        with patch(
            "src.training.train_all_models.ACTIVE_POLICY",
            active_policy,
        ):
            run_dir = run_pipeline(
                python="python",
                raw_dir=self.raw_dir,
                data_dir=self.data_dir,
                target_dir=self.target_dir,
                runs_dir=self.runs_dir,
                run_id=run_id,
                device="cpu",
                policy_epochs=1,
                value_epochs=1,
                strategic_epochs=1,
                policy_batch_size=1,
                value_batch_size=1,
                strategic_batch_size=1,
                overwrite_generated_data=False,
                activate_policy=False,
                run_command=fake_run,
            )

        manifest = json.loads((run_dir / "training_run.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(len(manifest["stages"]), 5)
        self.assertEqual(active_policy.read_bytes(), b"trained policy")

    def test_dry_run_does_not_create_training_outputs(self):
        run_pipeline(
            python="python",
            raw_dir=self.raw_dir,
            data_dir=self.data_dir,
            target_dir=self.target_dir,
            runs_dir=self.runs_dir,
            run_id="dry-run",
            device="cpu",
            policy_epochs=1,
            value_epochs=1,
            strategic_epochs=1,
            policy_batch_size=1,
            value_batch_size=1,
            strategic_batch_size=1,
            overwrite_generated_data=False,
            activate_policy=False,
            dry_run=True,
        )
        self.assertFalse(self.data_dir.exists())
        self.assertFalse(self.target_dir.exists())
        self.assertFalse(self.runs_dir.exists())

    def test_default_batch_sizes_are_gpu_friendly(self):
        import contextlib
        import io
        from src.training.train_all_models import main

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main([
                "--dry-run",
                "--input-dir", str(self.raw_dir),
                "--data-dir", str(self.data_dir),
                "--target-dir", str(self.target_dir),
                "--runs-dir", str(self.runs_dir),
                "--run-id", "batch-defaults",
                "--device", "cpu",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(buffer.getvalue().count("--batch-size 256"), 3)


if __name__ == "__main__":
    unittest.main()

"""Prepare fresh PGN datasets and train all Neural Chess models in sequence."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Sequence

from src.training.eta import estimated_finish_clock, format_duration


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "checkpoints" / "training_runs"
ACTIVE_POLICY = PROJECT_ROOT / "checkpoints" / "phase2_policy_diverse" / "best_policy.pt"


def _atomic_write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_paths(
    raw_dir: Path,
    data_dir: Path,
    target_dir: Path,
    runs_dir: Path,
) -> None:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"PGN input directory does not exist: {raw_dir}")
    pgn_files = [
        path for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pgn"
    ]
    if not pgn_files:
        raise FileNotFoundError(f"No .pgn files found under {raw_dir}")
    directories = (
        ("raw PGN input", raw_dir),
        ("processed dataset", data_dir),
        ("strategic targets", target_dir),
        ("model outputs", runs_dir),
    )
    for index, (left_name, left_path) in enumerate(directories):
        for right_name, right_path in directories[index + 1:]:
            if (
                _is_within(left_path, right_path)
                or _is_within(right_path, left_path)
            ):
                raise ValueError(
                    f"The {left_name} and {right_name} directories must be separate."
                )


def build_training_plan(
    python: str,
    raw_dir: Path,
    data_dir: Path,
    target_dir: Path,
    run_dir: Path,
    *,
    device: str,
    policy_epochs: int,
    value_epochs: int,
    strategic_epochs: int,
    policy_batch_size: int,
    value_batch_size: int,
    strategic_batch_size: int,
    overwrite_generated_data: bool,
    policy_num_workers: int = 0,
) -> list[tuple[str, list[str]]]:
    """Build the ordered, from-scratch pipeline command list."""
    policy_dir = run_dir / "policy"
    value_dir = run_dir / "value"
    strategic_dir = run_dir / "strategic"
    dataset_command = [
        python, "-m", "src.data.prepare_dataset",
        "--input-dir", str(raw_dir),
        "--output-dir", str(data_dir),
    ]
    if overwrite_generated_data:
        dataset_command.append("--overwrite")
    commands: list[tuple[str, list[str]]] = [
        ("Preparing fresh policy/value dataset", dataset_command),
    ]
    commands.extend([
        (
            "Generating strategic/tactical targets",
            [
                python, "-m", "src.data.prepare_phase3_targets",
                "--data-dir", str(data_dir),
                "--target-dir", str(target_dir),
                *(["--overwrite"] if overwrite_generated_data else []),
            ],
        ),
        (
            "Training policy network from scratch",
            [
                python, "-m", "src.training.train_policy",
                "--data-dir", str(data_dir),
                "--checkpoint-dir", str(policy_dir),
                "--epochs", str(policy_epochs),
                "--batch-size", str(policy_batch_size),
                "--device", device,
                "--num-workers", str(policy_num_workers),
                "--legal-move-loss",
            ],
        ),
        (
            "Training game-outcome value network from scratch",
            [
                python, "-m", "src.training.train_value",
                "--data-dir", str(data_dir),
                "--checkpoint-dir", str(value_dir),
                "--epochs", str(value_epochs),
                "--batch-size", str(value_batch_size),
                "--device", device,
            ],
        ),
        (
            "Training strategic/tactical network from scratch",
            [
                python, "-m", "src.training.train_strategic",
                "--data-dir", str(data_dir),
                "--target-dir", str(target_dir),
                "--checkpoint-dir", str(strategic_dir),
                "--epochs", str(strategic_epochs),
                "--batch-size", str(strategic_batch_size),
                "--device", device,
            ],
        ),
    ])
    return commands


def _estimate_remaining_seconds(
    data_dir: Path,
    stage_no: int,
    total_stages: int,
    policy_epochs: int,
    value_epochs: int,
    strategic_epochs: int,
) -> float | None:
    """Rough remaining-time estimate for stages that have not run yet.

    Uses calibrated seconds per 100k positions as a starting guess; the live
    per-epoch ETAs printed by each trainer are more accurate.
    """
    try:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        positions = int(manifest["train_positions"]) + int(manifest["validation_positions"])
    except (OSError, ValueError, KeyError):
        return None
    per_100k = positions / 100_000
    stage_costs = [
        43.0 * per_100k,
        43.0 * per_100k,
        13.0 * per_100k * policy_epochs,
        1.5 * per_100k * value_epochs,
        2.5 * per_100k * strategic_epochs,
    ]
    return sum(stage_costs[stage_no:total_stages])


def _install_policy(source: Path, destination: Path, *, replace: bool) -> bool:
    if not source.is_file():
        raise FileNotFoundError(f"Trained policy checkpoint not found: {source}")
    if destination.exists() and not replace:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def run_pipeline(
    *,
    python: str,
    raw_dir: Path,
    data_dir: Path,
    target_dir: Path,
    runs_dir: Path,
    run_id: str,
    device: str,
    policy_epochs: int,
    value_epochs: int,
    strategic_epochs: int,
    policy_batch_size: int,
    value_batch_size: int,
    strategic_batch_size: int,
    overwrite_generated_data: bool,
    activate_policy: bool,
    dry_run: bool = False,
    run_command: Callable[..., object] = subprocess.run,
    policy_num_workers: int = 0,
    resume: bool = False,
) -> Path:
    """Run data preparation and all model trainers; preserve unrelated artifacts."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Run ID may contain only letters, numbers, underscores, and hyphens.")
    if min(policy_epochs, value_epochs, strategic_epochs,
           policy_batch_size, value_batch_size, strategic_batch_size) < 1:
        raise ValueError("Epoch and batch-size values must all be positive.")

    _validate_paths(raw_dir, data_dir, target_dir, runs_dir)
    run_dir = runs_dir / run_id
    manifest_path = run_dir / "training_run.json"
    completed_stages: set[str] = set()
    existing_manifest: dict | None = None

    if resume and run_dir.exists():
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Cannot resume {run_dir}: training_run.json not found.")
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        completed_stages = {
            stage["name"]
            for stage in existing_manifest.get("stages", [])
            if stage.get("status") == "complete"
        }
    else:
        if run_dir.exists():
            raise FileExistsError(
                f"Training run already exists: {run_dir}. Choose a new --run-id."
            )
        if data_dir.exists() and any(data_dir.iterdir()) and not overwrite_generated_data:
            raise FileExistsError(
                f"Generated dataset directory is not empty: {data_dir}. "
                "Choose a fresh --data-dir or pass --overwrite-generated-data."
            )
        if target_dir.exists() and any(target_dir.iterdir()) and not overwrite_generated_data:
            raise FileExistsError(
                f"Strategic target directory is not empty: {target_dir}. "
                "Choose a fresh --target-dir or pass --overwrite-generated-data."
            )

    plan = build_training_plan(
        python,
        raw_dir,
        data_dir,
        target_dir,
        run_dir,
        device=device,
        policy_epochs=policy_epochs,
        value_epochs=value_epochs,
        strategic_epochs=strategic_epochs,
        policy_batch_size=policy_batch_size,
        value_batch_size=value_batch_size,
        strategic_batch_size=strategic_batch_size,
        overwrite_generated_data=overwrite_generated_data,
        policy_num_workers=policy_num_workers,
    )
    print(f"PGN source: {raw_dir}")
    print(f"Processed data: {data_dir}")
    print(f"Strategic targets: {target_dir}")
    print(f"Fresh model outputs: {run_dir}")
    print(f"Existing checkpoints will not be used to initialize training.")
    print(f"Device: {device}")
    for index, (label, command) in enumerate(plan, start=1):
        skip_tag = " [SKIP - ALREADY COMPLETE]" if label in completed_stages else ""
        print(f"{index}. {label}{skip_tag}")
        print("   " + subprocess.list2cmdline(command))
    if dry_run:
        return run_dir

    if existing_manifest is not None:
        manifest = existing_manifest
        manifest["status"] = "running"
        manifest["resumed_at"] = datetime.now().astimezone().isoformat()
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "run_id": run_id,
            "started_at": datetime.now().astimezone().isoformat(),
            "raw_dir": str(raw_dir),
            "data_dir": str(data_dir),
            "target_dir": str(target_dir),
            "run_dir": str(run_dir),
            "device": device,
            "training_from_scratch": True,
            "stages": [],
            "status": "running",
        }
    _atomic_write_json(manifest_path, manifest)

    try:
        pipeline_start = time.monotonic()
        for stage_no, (label, command) in enumerate(plan, start=1):
            if label in completed_stages:
                print(f"\n=== [Stage {stage_no}/{len(plan)}] {label} (skipped; already complete) ===", flush=True)
                continue
            print(f"\n=== [Stage {stage_no}/{len(plan)}] {label} ===", flush=True)
            stage_start = time.monotonic()
            run_command(command, cwd=PROJECT_ROOT, check=True)
            stage_seconds = time.monotonic() - stage_start
            manifest["stages"].append(
                {
                    "name": label,
                    "status": "complete",
                    "duration_seconds": round(stage_seconds, 2),
                }
            )
            _atomic_write_json(manifest_path, manifest)
            elapsed_total = time.monotonic() - pipeline_start
            print(
                f"[Pipeline Timer] Stage {stage_no} took {format_duration(stage_seconds)} | "
                f"total elapsed={format_duration(elapsed_total)}",
                flush=True,
            )
            remaining = _estimate_remaining_seconds(
                data_dir, stage_no, len(plan), policy_epochs, value_epochs,
                strategic_epochs,
            )
            if remaining is not None and stage_no < len(plan):
                print(
                    f"[Pipeline Timer] est. remaining={format_duration(remaining)} "
                    f"(est. finish {estimated_finish_clock(remaining)}; "
                    "rough estimate, refined by live per-epoch ETAs)",
                    flush=True,
                )

        trained_policy = run_dir / "policy" / "best_policy.pt"
        installed = _install_policy(
            trained_policy,
            ACTIVE_POLICY,
            replace=activate_policy,
        )
        if installed:
            print(f"\nNew policy activated for the app: {ACTIVE_POLICY}")
        else:
            print(
                "\nExisting app policy was preserved. To explicitly replace it, "
                "rerun with --activate-policy."
            )

        manifest["status"] = "complete"
        manifest["total_duration_seconds"] = round(time.monotonic() - pipeline_start, 2)
        manifest["completed_at"] = datetime.now().astimezone().isoformat()
        manifest["active_policy"] = str(ACTIVE_POLICY) if installed else None
        manifest["policy_checkpoint"] = str(trained_policy)
        manifest["value_checkpoint"] = str(run_dir / "value" / "best_value.pt")
        manifest["strategic_checkpoint"] = str(
            run_dir / "strategic" / "best_strategic.pt"
        )
        _atomic_write_json(manifest_path, manifest)
        print("\nAll training stages completed.")
        print(f"Total training wall time: {format_duration(time.monotonic() - pipeline_start)}")
        print(f"Run report: {manifest_path}")
        print(f"Value model (optional runtime model): {manifest['value_checkpoint']}")
        print(f"Strategic model (experimental): {manifest['strategic_checkpoint']}")
        return run_dir
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        manifest["failed_at"] = datetime.now().astimezone().isoformat()
        _atomic_write_json(manifest_path, manifest)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare new PGN data and train policy, value, and strategic networks from scratch."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrained_from_scratch",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrained_phase3_targets",
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0"], default="auto")
    parser.add_argument("--policy-epochs", type=int, default=20)
    parser.add_argument("--value-epochs", type=int, default=10)
    parser.add_argument("--strategic-epochs", type=int, default=15)
    parser.add_argument("--policy-batch-size", type=int, default=256)
    parser.add_argument("--value-batch-size", type=int, default=256)
    parser.add_argument("--strategic-batch-size", type=int, default=256)
    parser.add_argument(
        "--overwrite-generated-data",
        action="store_true",
        help="Replace only the selected processed-data and strategic-target directories.",
    )
    parser.add_argument(
        "--activate-policy",
        action="store_true",
        help="Replace the app's active policy checkpoint after all stages succeed.",
    )
    parser.add_argument(
        "--policy-num-workers",
        type=int,
        default=4 if (os.cpu_count() or 1) >= 4 else 0,
        help="DataLoader worker processes for policy training.",
    )
    parser.add_argument(
        "--resume-run-id",
        default="",
        help="Optional existing run_id to resume from its first incomplete stage.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show commands without creating files or starting training.",
    )
    args = parser.parse_args(argv)
    effective_run_id = args.resume_run_id.strip() or args.run_id

    paths = (args.input_dir, args.data_dir, args.target_dir, args.runs_dir)
    resolved = [path.expanduser().resolve() for path in paths]
    try:
        run_pipeline(
            python=sys.executable,
            raw_dir=resolved[0],
            data_dir=resolved[1],
            target_dir=resolved[2],
            runs_dir=resolved[3],
            run_id=effective_run_id,
            device=args.device,
            policy_epochs=args.policy_epochs,
            value_epochs=args.value_epochs,
            strategic_epochs=args.strategic_epochs,
            policy_batch_size=args.policy_batch_size,
            value_batch_size=args.value_batch_size,
            strategic_batch_size=args.strategic_batch_size,
            overwrite_generated_data=args.overwrite_generated_data,
            activate_policy=args.activate_policy,
            dry_run=args.dry_run,
            policy_num_workers=max(0, args.policy_num_workers),
            resume=bool(args.resume_run_id.strip()),
        )
    except (FileNotFoundError, FileExistsError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"\nTraining pipeline stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

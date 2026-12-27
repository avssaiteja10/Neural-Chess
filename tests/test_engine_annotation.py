from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import chess
import chess.engine
import numpy as np

from src.data.annotate_positions import (
    GameRecord,
    ShardWriter,
    _allocate_position_quotas,
    _assign_game_splits,
    _index_pgn_collection,
    _select_game_position_quotas,
    candidate_target_probabilities,
    engine_score_cp,
    load_game_split_manifest,
    prepare_output_directory,
)
from src.training.train_policy import ShardedChessDataset


class EngineAnnotationWriterTests(unittest.TestCase):
    def test_writer_creates_aligned_policy_training_shards(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "train"
            writer = ShardWriter(output, shard_size=2, candidate_count=3)
            features = np.zeros((18, 8, 8), dtype=np.float32)

            writer.add(features, 123, 0.25, [123], [120], [1.0])
            writer.add(features, 456, -0.5, [456, 789], [-30, -100], [0.7, 0.3])
            writer.close()

            x = np.load(output / "X_00000.npy", allow_pickle=False)
            y = np.load(output / "y_00000.npy", allow_pickle=False)
            z = np.load(output / "z_00000.npy", allow_pickle=False)

            self.assertEqual(x.shape, (2, 18, 8, 8))
            self.assertEqual(x.dtype, np.uint8)
            self.assertEqual(y.tolist(), [123, 456])
            self.assertEqual(y.dtype, np.uint16)
            self.assertTrue(np.allclose(z, [0.25, -0.5]))
            self.assertEqual(z.dtype, np.float32)
            m = np.load(output / "M_00000.npy", allow_pickle=False)
            c = np.load(output / "C_00000.npy", allow_pickle=False)
            p = np.load(output / "P_00000.npy", allow_pickle=False)
            self.assertEqual(m.shape, (2, 3))
            self.assertEqual(m.dtype, np.int32)
            self.assertEqual(m[0].tolist(), [123, -1, -1])
            self.assertEqual(c[1].tolist(), [-30, -100, -1000000])
            self.assertTrue(np.allclose(p[1], [0.7, 0.3, 0.0]))

    def test_output_can_be_loaded_by_existing_policy_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            writer = ShardWriter(root / "train", shard_size=10, candidate_count=2)
            writer.add(
                np.zeros((18, 8, 8), dtype=np.float32),
                100, 0.0, [100], [0], [1.0],
            )
            writer.close()

            dataset = ShardedChessDataset(root / "train")
            try:
                features, label, candidate_moves, candidate_probs = dataset[0]
                self.assertEqual(tuple(features.shape), (18, 8, 8))
                self.assertEqual(label.item(), 100)
                self.assertEqual(candidate_moves.tolist(), [100, -1])
                self.assertTrue(np.allclose(candidate_probs.numpy(), [1.0, 0.0]))
            finally:
                for array in dataset.x_shards + dataset.y_shards + dataset.m_shards + dataset.p_shards:
                    mmap = getattr(array, "_mmap", None)
                    if mmap is not None and not mmap.closed:
                        mmap.close()

    def test_writer_refuses_to_overwrite_existing_shards(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "train"
            output.mkdir()
            np.save(output / "X_00000.npy", np.zeros((1, 18, 8, 8), dtype=np.uint8))
            with self.assertRaises(FileExistsError):
                ShardWriter(output, shard_size=10, candidate_count=2)

    def test_multipv_soft_target_probabilities_are_normalized_and_rank_ordered(self):
        probabilities = candidate_target_probabilities([120, 20, -80], temperature_cp=100.0)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=7)
        self.assertGreater(probabilities[0], probabilities[1])
        self.assertGreater(probabilities[1], probabilities[2])

    def test_phase2_game_split_manifest_is_loaded_by_stable_game_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "games": [
                            {"game_id": "game-a", "split": "train"},
                            {"game_id": "game-b", "split": "val"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                load_game_split_manifest(manifest_path),
                {"game-a": "train", "game-b": "val"},
            )

    def test_output_directory_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            (output / "train").mkdir(parents=True)
            (output / "train" / "keep.txt").write_text("old", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                prepare_output_directory(output, overwrite=False)

            prepare_output_directory(output, overwrite=True)
            self.assertFalse((output / "train").exists())
            self.assertTrue(output.is_dir())

    def test_engine_score_is_converted_to_requested_perspective(self):
        info = {
            "score": chess.engine.PovScore(
                chess.engine.Cp(75), chess.WHITE
            )
        }
        self.assertEqual(engine_score_cp(info, chess.WHITE), 75)
        self.assertEqual(engine_score_cp(info, chess.BLACK), -75)

    def test_mate_score_is_capped(self):
        info = {
            "score": chess.engine.PovScore(
                chess.engine.Mate(3), chess.WHITE
            )
        }
        # python-chess uses mate_score minus the signed mate distance.
        self.assertEqual(engine_score_cp(info, chess.WHITE), 9997)
        self.assertEqual(engine_score_cp(info, chess.BLACK), -9997)

    def test_round_robin_index_respects_global_max_games_across_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            move_texts = (
                ("1. e4 e5 2. Nf3 Nc6 1-0", "1-0"),
                ("1. d4 d5 2. c4 e6 0-1", "0-1"),
                ("1. c4 e5 2. Nc3 Nf6 1/2-1/2", "1/2-1/2"),
                ("1. Nf3 d5 2. g3 Nf6 1-0", "1-0"),
            )
            paths = []
            for name, (moves_text, result) in zip(
                ("Anand.pgn", "Carlsen.pgn", "Gukesh.pgn", "sample.pgn"),
                move_texts,
            ):
                pgn_text = (
                    '[Event "Index Test"]\n'
                    '[Site "Local"]\n'
                    '[Date "2026.01.01"]\n'
                    '[Round "1"]\n'
                    '[White "White"]\n'
                    '[Black "Black"]\n'
                    f'[Result "{result}"]\n\n'
                    f'{moves_text}\n\n'
                )
                path = root / name
                path.write_text(pgn_text * 2, encoding="utf-8")
                paths.append(path)

            records, per_file, parsed, valid, skipped = _index_pgn_collection(
                paths, root, max_games=4, sample_every_plies=1
            )

            self.assertEqual(parsed, 4)
            self.assertEqual(valid, 4)
            self.assertEqual(skipped, 0)
            self.assertEqual(
                {name: data["parsed_games"] for name, data in per_file.items()},
                {"Anand.pgn": 1, "Carlsen.pgn": 1, "Gukesh.pgn": 1, "sample.pgn": 1},
            )
            self.assertTrue(all(len(records[name]) == 1 for name in records))

    def test_game_splits_are_deterministic_and_stratified_by_source(self):
        def make_records():
            return {
                "Anand.pgn": [GameRecord("Anand.pgn", i, f"a-{i}", 20 + i) for i in range(1, 11)],
                "Carlsen.pgn": [GameRecord("Carlsen.pgn", i, f"c-{i}", 15 + i) for i in range(1, 8)],
                "sample.pgn": [GameRecord("sample.pgn", i, f"s-{i}", 3 + i) for i in range(1, 6)],
            }

        first = make_records()
        second = make_records()
        _assign_game_splits(first, validation_fraction=0.10, seed=42)
        _assign_game_splits(second, validation_fraction=0.10, seed=42)

        first_mapping = {
            source: {record.game_index: record.split for record in records}
            for source, records in first.items()
        }
        second_mapping = {
            source: {record.game_index: record.split for record in records}
            for source, records in second.items()
        }
        self.assertEqual(first_mapping, second_mapping)
        for records in first.values():
            self.assertTrue(any(record.split == "train" for record in records))
            self.assertTrue(any(record.split == "val" for record in records))

    def test_position_budget_covers_every_nonempty_source_split_bucket(self):
        capacities = {
            ("Anand.pgn", "train"): 1000,
            ("Anand.pgn", "val"): 120,
            ("Carlsen.pgn", "train"): 1600,
            ("Carlsen.pgn", "val"): 180,
            ("Gukesh.pgn", "train"): 500,
            ("Gukesh.pgn", "val"): 60,
            ("sample.pgn", "train"): 30,
            ("sample.pgn", "val"): 5,
        }
        quotas = _allocate_position_quotas(capacities, max_positions=500)

        self.assertEqual(sum(quotas.values()), 500)
        self.assertEqual(set(quotas), set(capacities))
        self.assertTrue(all(quotas[key] >= 1 for key in capacities))
        self.assertTrue(all(0 <= quotas[key] <= capacities[key] for key in capacities))
        self.assertGreater(quotas[("sample.pgn", "train")], 0)
        self.assertGreater(quotas[("sample.pgn", "val")], 0)

    def test_unlimited_position_budget_uses_all_available_capacity(self):
        capacities = {
            ("Anand.pgn", "train"): 25,
            ("Anand.pgn", "val"): 5,
            ("sample.pgn", "train"): 7,
        }
        self.assertEqual(
            _allocate_position_quotas(capacities, max_positions=0),
            capacities,
        )

    def test_game_selection_never_places_one_game_in_both_splits(self):
        records = {
            "Anand.pgn": [GameRecord("Anand.pgn", i, f"a-{i}", 10) for i in range(1, 6)],
            "sample.pgn": [GameRecord("sample.pgn", i, f"s-{i}", 4) for i in range(1, 4)],
        }
        _assign_game_splits(records, validation_fraction=0.2, seed=7)
        capacities = {
            (source, split): sum(
                record.sample_positions
                for record in source_records
                if record.split == split
            )
            for source, source_records in records.items()
            for split in ("train", "val")
        }
        quotas = _allocate_position_quotas(capacities, max_positions=20)
        selected = _select_game_position_quotas(records, quotas, seed=7)

        for source, games in selected.items():
            assigned = {
                record.game_index: record.split for record in records[source]
            }
            for game_index, (split, take, game_id) in games.items():
                self.assertEqual(assigned[game_index], split)
                self.assertGreater(take, 0)
                self.assertLessEqual(
                    take,
                    next(
                        record.sample_positions
                        for record in records[source]
                        if record.game_index == game_index
                    ),
                )


if __name__ == "__main__":
    unittest.main()

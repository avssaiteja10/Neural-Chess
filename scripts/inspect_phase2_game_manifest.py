"""Find and validate the Phase 2 game-level train/validation split manifest.

Run from the chess project root:
    python scripts/inspect_phase2_game_manifest.py --data-root data

This script is read-only. It does not modify datasets or manifests.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def validate_games_manifest(payload: Any) -> tuple[bool, str, dict[str, str] | None]:
    if not isinstance(payload, dict):
        return False, "JSON root is not an object", None
    games = payload.get("games")
    if not isinstance(games, list):
        keys = ", ".join(sorted(map(str, payload.keys()))) or "(no keys)"
        return False, f"No games[] list; root keys: {keys}", None

    mapping: dict[str, str] = {}
    for index, record in enumerate(games):
        if not isinstance(record, dict):
            return False, f"games[{index}] is not an object", None
        game_id = record.get("game_id")
        split = record.get("split")
        if not isinstance(game_id, str) or not game_id.strip():
            return False, f"games[{index}] has no non-empty game_id", None
        if split not in ("train", "val"):
            return False, f"games[{index}] has invalid split={split!r}", None
        previous = mapping.get(game_id)
        if previous is not None and previous != split:
            return False, f"game_id {game_id!r} occurs in both splits", None
        mapping[game_id] = split

    if not mapping:
        return False, "games[] is empty", None
    train = sum(split == "train" for split in mapping.values())
    val = sum(split == "val" for split in mapping.values())
    return True, f"{len(mapping):,} unique games (train={train:,}, val={val:,})", mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Data directory not found: {data_root}")

    preferred = [
        data_root / "processed_phase2_game_manifest",
        data_root / "processed_phase2_diverse",
        data_root / "processed_phase2",
    ]
    search_roots = [path for path in preferred if path.exists()]
    if not search_roots:
        search_roots = [data_root]

    files: set[Path] = set()
    for root in search_roots:
        if root.is_file() and root.suffix.lower() == ".json":
            files.add(root)
        elif root.is_dir():
            files.update(path for path in root.rglob("*.json") if path.is_file())

    if not files:
        print(f"No JSON files found under: {', '.join(str(p) for p in search_roots)}")
        return 2

    valid: list[tuple[Path, dict[str, str], str]] = []
    print("Phase 2 manifest inventory (read-only)\n")
    for path in sorted(files):
        try:
            payload = read_json(path)
            ok, detail, mapping = validate_games_manifest(payload)
        except Exception as exc:  # report corrupt candidate without aborting inventory
            ok, detail, mapping = False, f"Could not parse JSON: {type(exc).__name__}: {exc}", None
        label = "VALID GAME SPLIT" if ok else "not a game split manifest"
        print(f"[{label}] {path}")
        print(f"  {detail}")
        if ok and mapping is not None:
            valid.append((path, mapping, detail))

    print()
    if not valid:
        print("RESULT: No supported games[] split manifest found.")
        print("Do not pass data/processed_phase2_diverse/manifest.json to --split-manifest.")
        print("Keep the existing files; the next step is to inspect the Phase 2 manifest writer.")
        return 3

    reference = valid[0][1]
    same = all(item[1] == reference for item in valid[1:])
    if len(valid) == 1 or same:
        chosen = valid[0][0]
        print(f"RESULT: Use this --split-manifest path:\n{chosen}")
        if len(valid) > 1:
            print("Other valid candidates contain the same game-to-split mapping.")
        return 0

    print("RESULT: Multiple valid manifests contain DIFFERENT game splits.")
    print("Do not choose automatically. Preserve all files and inspect the Phase 2 split provenance.")
    for path, _, detail in valid:
        print(f"  {path} — {detail}")
    return 4


if __name__ == "__main__":
    raise SystemExit(main())

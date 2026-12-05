"""Partition inventory reads dates only; label loading is an owner-only build step."""

import hashlib
import json
import re
from pathlib import Path
from src.data.simulation import chronological_split, validate_panel


def inventory(path: Path) -> dict:
    counts = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = re.search(r'"valuation_date"\s*:\s*"(\d{4}-\d{2}-\d{2})"', line)
            if match is None:
                raise ValueError("Missing ISO valuation date")
            day = match.group(1)
            counts[day] = counts.get(day, 0) + 1
    parts = chronological_split([dict(valuation_date=day) for day in sorted(counts)])
    return {
        name: dict(
            start=rows[0]["valuation_date"],
            end=rows[-1]["valuation_date"],
            snapshots=sum(counts[row["valuation_date"]] for row in rows),
        )
        for name, rows in parts.items()
    }


def fingerprint(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_partitions(path: Path, manifest: dict, include_calibration: bool = False) -> dict:
    names = ["train", "validation"] + (["calibration"] if include_calibration else [])
    parts = {name: [] for name in names}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            day = re.search(r'"valuation_date"\s*:\s*"(\d{4}-\d{2}-\d{2})"', line).group(1)
            for name in names:
                if manifest[name]["start"] <= day <= manifest[name]["end"]:
                    parts[name].append(json.loads(line))
                    break
    history = [row for name in names for row in parts[name]]
    validate_panel(history)  # Includes duplicate, identity, lifetime and strict history checks.
    for name, rows in parts.items():
        if len(rows) != manifest[name]["snapshots"]:
            raise ValueError("Partition count changed")
    return parts

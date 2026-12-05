"""Copy an existing trusted inference bundle into a write-once local release."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from src.inference.service import load_valuation_bundle


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory: Path, manifest: dict) -> None:
    root = directory.resolve()
    for relative, expected in manifest["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or checksum(path) != expected:
            raise ValueError(f"Release checksum/path mismatch: {relative}")
    load_valuation_bundle(root / "uncertainty", root / "point", trusted=True)


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/releases/v1"))
    parser.add_argument("--manifest", type=Path, default=Path("releases/v1/manifest.json"))
    parser.add_argument("--trust-local-artifacts", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.directory, json.loads(args.manifest.read_text()))
    else:
        if args.directory.exists() or args.manifest.exists():
            raise ValueError("Release directory and manifest must be new")
        bundle = load_valuation_bundle(trusted=True)
        args.directory.mkdir(parents=True)
        for source, target in ((Path("models/phase3/dcf"), "point"), (Path("models/phase4"), "uncertainty")):
            shutil.copytree(source, args.directory / target)
        manifest = dict(
            release="v1",
            trust="Only load owner-produced local artifacts",
            compatibility=bundle.health().model_dump(mode="json"),
            files={
                path.relative_to(args.directory).as_posix(): checksum(path)
                for path in args.directory.rglob("*")
                if path.is_file()
            },
        )
        verify(args.directory, manifest)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Local release verified; nothing published")


if __name__ == "__main__":
    main()

"""Export selected existing aggregate reports and plots; never evaluate raw holdout rows."""

import hashlib
import json
from pathlib import Path
import shutil


def main() -> None:
    selected = [
        "phase3/comparison.json",
        "phase3/validation.png",
        "phase3_1/eligibility.csv",
        "phase4/construction_diagnostics.json",
        "phase4/calibration_diagnostics.png",
        "phase6/performance_benchmark.json",
        "phase6_holdout/final_evaluation.json",
        "engineering_audit/stratified_sensitivity.json",
        "engineering_audit/dependency_audit.json",
    ]
    records = []
    for relative in selected:
        source = Path("reports") / relative
        if not source.exists():
            continue
        destination = Path("evidence") / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            data = json.loads(source.read_text())
            # Remove machine-local file locations. Aggregates, provenance and subgroup counts remain.
            for key in ("sample_input", "sample_predictions_file"):
                data.pop(key, None)
            destination.write_text(json.dumps(data, indent=2), encoding="utf-8")
        else:
            shutil.copyfile(source, destination)
        records.append(
            dict(
                source=source.as_posix(),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                exported=destination.as_posix(),
                exported_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            )
        )
    Path("evidence/provenance.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

# Phase 2 completion report

Inspection found the Phase 1 foundation with two passing tests and uncommitted files. Original assignment PDF remains absent. Docker execution remains unverified. Python 3.11.9 standard-library runtime retained, with existing hash-pinned pytest and Hypothesis development dependencies.

Implemented source files are src/pricing/engine.py, src/data/simulation.py and scripts/phase2.py. Added tests/test_pricing.py, tests/test_simulation.py and docs/dataset_schema.md. Updated README.md, Dockerfile, docs/architecture.md, docs/financial_assumptions.md, docs/data_strategy.md, docs/development_plan.md and docs/ai_audit_log.md. This report is docs/phase2_report.md. Generated data/sample/smoke and reports/{benchmark,stress,repriced} each contain observations.jsonl, simulator_truth.jsonl and benchmark.json. Repricing has an empty simulator truth file because hidden truth is unnecessary for pricing.

Public source findings and restrictions are documented in data_strategy.md. All generated inputs and labels are synthetic. Dataset definitions and feature availability are in dataset_schema.md. ACT/365F conventions and formulas are in financial_assumptions.md.

## Measured benchmark

CPU is Intel Core i5-12500H, 16 logical processors. Execution is single-process CPU. Environment and numeric measurements follow.

```json
{
  "environment": {
    "python": "3.11.9",
    "platform": "Windows-10-10.0.26300-SP0",
    "processor": "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel",
    "logical_cpus": 16
  },
  "rows": 104000,
  "trades": 39458,
  "bonds": 1000,
  "metrics": {
    "count": 39458,
    "mae": 129.1163127267495,
    "rmse": 234.5825086200833,
    "median_absolute_error": 55.7470366714133,
    "mean_signed_error": -85.49596335160426
  },
  "batch_seconds": 7.115259799999876,
  "rows_per_second": 14616.472612848487,
  "single_median_seconds": 1.6199999663513154e-05,
  "single_p95_seconds": 1.7800000023271423e-05,
  "elapsed_seconds": 25.542658800000027,
  "splits": {
    "train": {
      "rows": 62000,
      "trades": 25542,
      "start": "2022-01-03",
      "end": "2023-03-06"
    },
    "validation": {
      "rows": 10000,
      "trades": 3756,
      "start": "2023-03-13",
      "end": "2023-05-15"
    },
    "calibration": {
      "rows": 16000,
      "trades": 3577,
      "start": "2023-05-22",
      "end": "2023-09-04"
    },
    "test": {
      "rows": 16000,
      "trades": 6583,
      "start": "2023-09-11",
      "end": "2023-12-25"
    }
  },
  "groups": {
    "credit_rating": {
      "A": {
        "count": 4968,
        "mae": 64.7790403547519,
        "rmse": 115.79074773199616,
        "median_absolute_error": 28.640157399352177,
        "mean_signed_error": -60.20410719180685
      },
      "AA": {
        "count": 6884,
        "mae": 72.25677871809735,
        "rmse": 121.58049597901068,
        "median_absolute_error": 42.45616858334449,
        "mean_signed_error": -66.4632627666222
      },
      "AAA": {
        "count": 5502,
        "mae": 78.0676292450934,
        "rmse": 135.7747572066772,
        "median_absolute_error": 43.174176849917785,
        "mean_signed_error": -77.28319231276849
      },
      "B": {
        "count": 5878,
        "mae": 183.46167778957542,
        "rmse": 305.0412505960873,
        "median_absolute_error": 77.20657526474645,
        "mean_signed_error": -99.84479209399689
      },
      "BB": {
        "count": 6874,
        "mae": 108.58750968237756,
        "rmse": 180.2710925466802,
        "median_absolute_error": 51.30229974464237,
        "mean_signed_error": -37.58365867779584
      },
      "BBB": {
        "count": 4176,
        "mae": 92.73953673326963,
        "rmse": 155.30755701219292,
        "median_absolute_error": 39.92860446077458,
        "mean_signed_error": -45.777671790705924
      },
      "CCC": {
        "count": 5176,
        "mae": 315.6504724277177,
        "rmse": 446.1913801735566,
        "median_absolute_error": 211.84042643202133,
        "mean_signed_error": -223.19458603762655
      }
    },
    "liquidity_category": {
      "high": {
        "count": 24720,
        "mae": 121.56263972452689,
        "rmse": 223.53653261274331,
        "median_absolute_error": 52.931773341553026,
        "mean_signed_error": -75.0386478620145
      },
      "moderate": {
        "count": 12280,
        "mae": 128.5793220420842,
        "rmse": 233.84119724620805,
        "median_absolute_error": 54.64514641687538,
        "mean_signed_error": -89.18106389666384
      },
      "severe": {
        "count": 2458,
        "mae": 207.7660451200097,
        "rmse": 328.10931422974784,
        "median_absolute_error": 111.67319017687072,
        "mean_signed_error": -172.25422381105395
      }
    },
    "market_regime": {
      "normal": {
        "count": 35423,
        "mae": 120.02830176515235,
        "rmse": 219.5484206429496,
        "median_absolute_error": 51.629739327559946,
        "mean_signed_error": -92.96352005847321
      },
      "stress": {
        "count": 4035,
        "mae": 208.8993641003942,
        "rmse": 339.0673072546306,
        "median_absolute_error": 109.99730207799712,
        "mean_signed_error": -19.938773456333248
      }
    }
  }
}
```

Elapsed time includes generation, validation, baseline pricing and observation/truth serialization. It excludes interpreter startup and final report serialization. The benchmark completed in under 180 seconds on this host. Future training and container timings remain unverified.

Independent stress scenario uses seed 91, 100 bonds, 20 unfamiliar issuer IDs and 26 stressed weeks. Its measured errors follow.

```json
{
  "count": 549,
  "mae": 311.08785979179515,
  "rmse": 491.8711598506245,
  "median_absolute_error": 175.5718909842126,
  "mean_signed_error": -8.294180587664384
}
```

## Sample observations

```json
[
  {
    "bond_id": "main-B0",
    "valuation_date": "2022-01-03",
    "credit_rating": "BBB",
    "face_value": 1000,
    "last_observed_price": null,
    "observed_transaction_price": null,
    "baseline_price": 1082.538495013269
  },
  {
    "bond_id": "main-B1",
    "valuation_date": "2022-01-03",
    "credit_rating": "AAA",
    "face_value": 5000,
    "last_observed_price": null,
    "observed_transaction_price": null,
    "baseline_price": 3309.0401807544
  },
  {
    "bond_id": "main-B2",
    "valuation_date": "2022-01-03",
    "credit_rating": "AAA",
    "face_value": 5000,
    "last_observed_price": null,
    "observed_transaction_price": 5623.629806187001,
    "baseline_price": 5398.843626122477
  }
]
```

## Verification

Executed python -m pytest through .venv/Scripts/python. Final suite result was 22 passed, 0 failed in 0.55 seconds. Executed the smoke, benchmark, stress and existing-file repricing commands documented in README. All completed successfully. Numeric-string validation was strengthened after review and covered by regression tests. See the AI audit log for diagnosis and correction.

## Limitations and Phase 3

Weekly synthetic dynamics, assumption-driven spread levels, simplified recovery and regular USD schedules limit real-world interpretation. Currency metrics mix face sizes. Latency measurements repeatedly price one instrument and batch throughput covers a heterogeneous panel. Memory usage was not profiled. The original assignment and Docker remain blockers to those verification steps. Phase 3 should freeze training-only transforms and issuer exclusions, compare financial, linear, random forest and two XGBoost approaches on validation, and preserve calibration and final test use. No model training was performed.

## Repository files

```text
.dockerignore
.gitignore
AGENTS.md
benchmarks\.gitkeep
data\processed\.gitkeep
data\raw\.gitkeep
Dockerfile
docs\ai_audit_log.md
docs\architecture.md
docs\data_strategy.md
docs\dataset_schema.md
docs\development_plan.md
docs\financial_assumptions.md
Makefile
models\.gitkeep
pyproject.toml
README.md
requirements-dev.txt
requirements.txt
scripts\.gitkeep
scripts\phase2.py
src\__init__.py
src\api\.gitkeep
src\dashboard\.gitkeep
src\data\.gitkeep
src\data\simulation.py
src\inference\.gitkeep
src\ml\.gitkeep
src\pricing\.gitkeep
src\pricing\engine.py
src\uncertainty\.gitkeep
SUBMISSION.md
tests\test_foundation.py
tests\test_pricing.py
tests\test_simulation.py
data/sample/smoke/{observations.jsonl,simulator_truth.jsonl,benchmark.json}
reports/{benchmark,stress,repriced}/{observations.jsonl,simulator_truth.jsonl,benchmark.json}
```
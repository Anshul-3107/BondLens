# BondLens — VIT × Yubi Problem 2

## Team and frozen revision

Author: Anshul Arohi (`anshularohi31072004@gmail.com`). Repository baseline checkpoint `7831510` on `master` (Phases 5–8 completed on top pending final commit tag). The original assignment PDF and external deadline were absent at initialization; requirements and evaluation reflect the supplied brief.

## Approach and assumptions

BondLens values performing fixed-rate bullet USD corporate bonds (`annual`, `semiannual`, `quarterly`, and `zero-coupon` regular schedules; `ACT/365F` accrual and discounting; continuous linear zero curve over `(0, 1, 5, 30)` years; clean price per 100 face and face USD) without a current trade. Public data checks (FINRA TRACE, FRED `BAMLC0A0CM`, US Treasury CSVs, CCIL, WRDS) lacked complete point-in-time corporate terms and redistribution rights, so all observations (`104,000` weekly snapshots, `39,458` trades across `1,000` bonds / `100` issuers) are seeded synthetic data with hidden state (`latent_fair_value`, `hazard`, `issuer_risk`) strictly excluded.

Chronological 60/10/15/15 splits partition whole dates across train (`25,542` trades), validation (`3,756`), calibration (`3,577`), and test (`6,583`). On validation (`3,298` normal, `458` stress), unconstrained Ridge (`1.375` MAE), Random Forest (`1.097`), XGBoost (`1.132`), and Hybrid (`1.125`) improved aggregate MAE over DCF (`1.995`) but failed directional counterfactual gates (`23`–`79` violations across `100` rate/credit/liquidity/coupon shocks) and underperformed DCF in stress (`4.56`–`5.30` vs. `4.230`). Deterministic **DCF** was frozen as the sole eligible point estimator.

Split conformal calibration (`n=3,577`, 1-indexed `ceil((n+1)c)` without interpolation) attaches finite-sample radii (`5.810`, `7.812`, `9.713`, `18.059` per 100 face at `80%`, `90%`, `95%`, `99%`), explicitly returning unbounded (`null`) intervals when `rank > n` and unclipped negative clean estimates when `dirty < accrued`. A 100-tree Isolation Forest (`threshold=0.5225` at the validation `0.95` quantile) plus training min/max and category checks flag unfamiliar inputs as `review_required` without widening intervals. FastAPI (`src/api/`) and Streamlit (`src/dashboard/`) call one shared `ValuationBundle` batch path (`src/inference/`) with startup fingerprint verification, derived-field checks, suppressed unsupported estimates, and machine-readable `reason_codes`.

## Reproduction

Tested on Windows 10 (`Python 3.11.9`, Intel Core i5-12500H, `16` logical CPUs, single-threaded BLAS/OMP, hash-locked `requirements-dev.txt`):

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m scripts.phase4 verify --trust-local-artifacts
.\.venv\Scripts\python.exe -m scripts.phase6 benchmark --trust-local-artifacts --output reports/phase6
$env:BONDLENS_TRUST_LOCAL_ARTIFACTS = "1"; .\.venv\Scripts\python.exe -m uvicorn src.api.app:app
```

Measured serving benchmark (`480` smoke rows): cold bundle load `0.036s`, first valuation `0.018s` (`2.16 MiB`), warm singleton median `12.03 ms` (`17.76 ms` p95), FastAPI `TestClient` median `16.70 ms` (`20.62 ms` p95), `1,000`-row batch `2.67s` (`375.2 rows/s`, `11.83 MiB`), end-to-end sample `1.270s` (`12.23 MiB`, passing the `<=180s` gate). [Dockerfile](Dockerfile) pins `python:3.11.9-slim` by digest; container execution remains unverified locally because `docker` is absent.

## Evidence and limitations

On an owner-authorized fresh locked holdout (`seed=2026`, `2024-01-01`..`2024-06-24`, `2,840` trades across `300` unseen bonds / `30` unseen issuers), DCF achieved normalized MAE `3.832`, RMSE `5.051`, $R^2$ `0.9516` (`\$193.81` currency MAE; `3.654` normal vs. `4.576` stress). Empirical coverage at `80%` / `90%` / `95%` / `99%` was `76.4%` (`width 11.62`), `87.0%` (`15.62`), `93.4%` (`19.43`), and `99.9%` (`36.12`), with `32.2%` overall review rate (`915` flagged; `1,925` accepted with `88.0%` / `93.2%` accepted coverage at `90%` / `95%`). Because training covered only `normal` regime (`weeks 0–61`), `100%` of `548` holdout stress trades were flagged vs. `16.0%` of normal trades. Constant-width intervals showed subgroup gaps under heteroskedastic risk (`80%` coverage: `AAA` `92.3%` vs. `CCC` `44.6%`; `under5` `95.5%` vs. `over10` `67.9%`; `severe` liquidity `68.9%`). Serial dependence, MNAR trade selection, regime drift, and synthetic calibration limit real-market guarantees. All `90` non-training tests pass (plus `5` owner-executed `--run-training` tests prior to Phases 5–7).

## AI assistance

Development assistance is audited in [docs/ai_audit_log.md](docs/ai_audit_log.md). Verified fixes caught through review and testing include digest-pinning the Docker image, rejecting typed numeric strings and nonfinite targets, sanitizing XGBoost `NaN` metadata for strict JSON, fail-fast selector checks and regime count correction, safe histogram binning for near-constant conformal widths, consistent `float64` casting for missing trade history in `OODDetector`, and sanitizing non-finite floats in FastAPI 422 validation errors.

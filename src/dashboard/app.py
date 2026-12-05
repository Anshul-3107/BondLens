"""Streamlit dashboard for BondLens interactive valuation, review queues, and audit diagnostics."""

from datetime import date
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from src.dashboard.helpers import (
    build_presets,
    build_valuation_request_dict,
    load_report_artifacts,
    predict_items,
    summarize_batch,
    subgroup_coverage_table,
)
from src.inference.service import ValuationBundle, load_valuation_bundle


@st.cache_resource(show_spinner=False)
def _cached_bundle(uncertainty_dir: str, point_dir: str, trusted: bool) -> ValuationBundle:
    return load_valuation_bundle(Path(uncertainty_dir), Path(point_dir), trusted=trusted)


def _plot_intervals(result: dict) -> plt.Figure | None:
    intervals = [b for b in result.get("intervals", []) if b["status"] == "finite"]
    if not intervals or result.get("normalized_price") is None:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    point = result["normalized_price"]
    labels = [f"{int(round(b['coverage'] * 100))}%" for b in intervals]
    y_pos = list(range(len(intervals)))
    for idx, bound in enumerate(intervals):
        ax.plot([bound["lower_100"], bound["upper_100"]], [idx, idx], linewidth=6, alpha=0.65)
        ax.scatter([bound["lower_100"], bound["upper_100"]], [idx, idx], zorder=3)
    ax.axvline(point, color="black", linestyle="--", label=f"Point ({point:.2f})")
    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel("Clean price per 100 face")
    ax.set_title("Calibrated Conformal Prediction Intervals")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="BondLens Valuation & Uncertainty", layout="wide")
    st.title("BondLens — Illiquid Corporate Bond Valuation")
    st.caption(
        "Point-in-time clean price estimation, split-conformal prediction intervals, "
        "and Isolation Forest OOD review diagnostics (synthetic benchmark & frozen DCF)."
    )

    with st.sidebar:
        st.header("Inference Connection")
        mode = st.radio("Mode", ("In-Process Bundle", "FastAPI HTTP"))
        bundle: ValuationBundle | None = None
        api_url: str | None = None
        if mode == "In-Process Bundle":
            uncertainty_dir = st.text_input(
                "Uncertainty bundle", value=os.environ.get("BONDLENS_UNCERTAINTY_DIR", "models/phase4")
            )
            point_dir = st.text_input("Point model", value=os.environ.get("BONDLENS_POINT_DIR", "models/phase3/dcf"))
            env_trust = os.environ.get("BONDLENS_TRUST_LOCAL_ARTIFACTS", "").strip().lower() in ("1", "true", "yes")
            trusted = st.checkbox("Trust local joblib artifacts", value=env_trust)
            if trusted:
                try:
                    bundle = _cached_bundle(uncertainty_dir, point_dir, trusted=True)
                    health = bundle.health().model_dump(mode="json")
                    st.success(f"Loaded {health['point_model']} ({health['model_version']})")
                    st.json(
                        {
                            "method": health["active_method"],
                            "calibration_n": health["calibration_n"],
                            "coverages": health["coverage_levels"],
                            "ood_enabled": health["ood_enabled"],
                            "ood_threshold": health["ood_threshold"],
                        }
                    )
                except Exception as exc:
                    st.error(f"Bundle load failed: {exc}")
            else:
                st.warning("Check 'Trust local joblib artifacts' or set BONDLENS_TRUST_LOCAL_ARTIFACTS=1.")
        else:
            api_url = st.text_input("FastAPI base URL", value="http://127.0.0.1:8000")

    tab_single, tab_batch, tab_audit = st.tabs(
        ["Single Bond Valuation", "Batch & Review Queue", "Audit, Conformal & Holdout"]
    )

    with tab_single:
        presets = build_presets()
        preset_name = st.selectbox("Load scenario preset", list(presets.keys()))
        preset = presets[preset_name]
        curves = preset.get("curve_zero_rates") or [0.025, 0.027, 0.031, 0.034]

        with st.form("single_bond_form"):
            c1, c2, c3, c4 = st.columns(4)
            bond_id = c1.text_input("bond_id", value=str(preset["bond_id"]))
            issuer_id = c2.text_input("issuer_id", value=str(preset["issuer_id"]))
            instrument_type = c3.selectbox(
                "instrument_type",
                ("fixed_bullet", "callable", "floating", "convertible", "structured"),
                index=0 if preset.get("instrument_type", "fixed_bullet") == "fixed_bullet" else 1,
            )
            currency = c4.text_input("currency", value=str(preset.get("currency", "USD")))

            c5, c6, c7, c8 = st.columns(4)
            sector = c5.text_input("sector (blank = missing)", value=preset.get("sector") or "")
            credit_rating = c6.text_input("credit_rating", value=str(preset.get("credit_rating", "BBB")))
            face_value = c7.number_input(
                "face_value (USD)", min_value=1.0, value=float(preset["face_value"]), step=100.0
            )
            coupon_rate = c8.number_input(
                "coupon_rate (decimal)",
                min_value=0.0,
                max_value=1.0,
                value=float(preset["coupon_rate"]),
                step=0.005,
                format="%.4f",
            )

            c9, c10, c11, c12 = st.columns(4)
            coupon_frequency = c9.selectbox(
                "coupon_frequency",
                (1, 2, 4, 12),
                index=(1, 2, 4, 12).index(int(preset["coupon_frequency"]))
                if int(preset["coupon_frequency"]) in (1, 2, 4, 12)
                else 1,
            )
            issue_d = c10.date_input("issue_date", value=date.fromisoformat(str(preset["issue_date"])))
            maturity_d = c11.date_input("maturity_date", value=date.fromisoformat(str(preset["maturity_date"])))
            valuation_d = c12.date_input("valuation_date", value=date.fromisoformat(str(preset["valuation_date"])))

            k1, k2, k3, k4 = st.columns(4)
            zero_0 = k1.number_input("zero_0 (decimal)", value=float(curves[0]), step=0.001, format="%.5f")
            zero_1 = k2.number_input("zero_1 (decimal)", value=float(curves[1]), step=0.001, format="%.5f")
            zero_5 = k3.number_input("zero_5 (decimal)", value=float(curves[2]), step=0.001, format="%.5f")
            zero_30 = k4.number_input("zero_30 (decimal)", value=float(curves[3]), step=0.001, format="%.5f")

            m1, m2, m3, m4 = st.columns(4)
            benchmark_spread = m1.number_input(
                "benchmark_credit_spread_bps",
                min_value=0.0,
                value=float(preset["benchmark_credit_spread_bps"]),
                step=5.0,
            )
            bid_ask = m2.number_input(
                "bid_ask_spread_proxy_bps", min_value=0.0, value=float(preset["bid_ask_spread_proxy_bps"]), step=5.0
            )
            market_vol = m3.number_input(
                "market_volatility", min_value=0.0, value=float(preset["market_volatility"]), step=0.005, format="%.4f"
            )
            regime = m4.selectbox(
                "market_regime", ("normal", "stress"), index=0 if preset["market_regime"] == "normal" else 1
            )

            h1, h2, h3, h4, h5 = st.columns(5)
            has_prior = h1.checkbox("Has prior trade", value=preset.get("days_since_last_trade") is not None)
            days_stale = h2.number_input(
                "days_since_last_trade", min_value=1, value=int(preset.get("days_since_last_trade") or 14), step=1
            )
            last_price = h3.number_input(
                "last_observed_price",
                min_value=0.01,
                value=float(preset.get("last_observed_price") or face_value),
                step=10.0,
            )
            hist_vol = h4.number_input(
                "historical_trading_volume",
                min_value=0.0,
                value=float(preset.get("historical_trading_volume", 0.0)),
                step=10000.0,
            )
            hist_freq = h5.number_input(
                "historical_trade_frequency",
                min_value=0.0,
                value=float(preset.get("historical_trade_frequency", 0.0)),
                step=0.01,
                format="%.4f",
            )

            submitted = st.form_submit_button("Value Bond")

        if submitted:
            try:
                payload = build_valuation_request_dict(
                    bond_id=bond_id,
                    issuer_id=issuer_id,
                    instrument_type=instrument_type,
                    currency=currency,
                    sector=sector,
                    credit_rating=credit_rating,
                    face_value=face_value,
                    coupon_rate=coupon_rate,
                    coupon_frequency=coupon_frequency,
                    issue_date=issue_d,
                    maturity_date=maturity_d,
                    valuation_date=valuation_d,
                    curve_zero_rates=[zero_0, zero_1, zero_5, zero_30],
                    benchmark_credit_spread_bps=benchmark_spread,
                    historical_trading_volume=hist_vol,
                    historical_trade_frequency=hist_freq,
                    has_prior_trade=has_prior,
                    days_since_last_trade=days_stale,
                    last_observed_price=last_price,
                    bid_ask_spread_proxy_bps=bid_ask,
                    market_volatility=market_vol,
                    market_regime=regime,
                )
                _, results = predict_items([payload], bundle=bundle, api_url=api_url)
                res = results[0]
                if not res["actionable"]:
                    st.warning(
                        "Manual review required before using this valuation. OOD verification and finite intervals are required for actionability."
                    )
                m_cols = st.columns(5)
                m_cols[0].metric("Status", res["status"])
                m_cols[1].metric(
                    "Clean Price (USD)", f"${res['price']:,.2f}" if res["price"] is not None else "Suppressed"
                )
                m_cols[2].metric(
                    "Price / 100 Face",
                    f"{res['normalized_price']:.3f}" if res["normalized_price"] is not None else "Suppressed",
                )
                m_cols[3].metric(
                    "DCF Baseline (USD)",
                    f"${res['baseline_price']:,.2f}" if res["baseline_price"] is not None else "Suppressed",
                )
                m_cols[4].metric(
                    "Anomaly Score", f"{res['anomaly_score']:.4f}" if res["anomaly_score"] is not None else "N/A"
                )

                st.write("**Reason codes:**", res["reason_codes"] or ["NONE (within reference)"])
                if res["out_of_range"] or res["unfamiliar_categories"] or res["data_quality_warnings"]:
                    st.write(
                        "**Diagnostics:**",
                        {
                            "out_of_range": res["out_of_range"],
                            "unfamiliar_categories": res["unfamiliar_categories"],
                            "data_quality_warnings": res["data_quality_warnings"],
                        },
                    )
                if res["intervals"]:
                    st.dataframe(pd.DataFrame(res["intervals"]), use_container_width=True)
                    fig = _plot_intervals(res)
                    if fig is not None:
                        st.pyplot(fig)
                        plt.close(fig)
                st.caption("Limitations: " + "; ".join(res.get("reliability_limitations", [])))
            except Exception as exc:
                st.error(f"Validation or valuation failed: {exc}")

    with tab_batch:
        uploaded = st.file_uploader("Upload JSONL observations", type=["jsonl", "json"])
        use_smoke = st.checkbox("Use local smoke sample (data/sample/smoke/observations.jsonl)", value=uploaded is None)
        max_rows = st.slider("Max rows to score", min_value=10, max_value=500, value=100, step=10)
        if st.button("Run Batch Valuation"):
            try:
                if uploaded is not None:
                    if uploaded.size > 2_097_152:
                        raise ValueError("Upload limit is 2 MiB")
                    lines = uploaded.getvalue().decode("utf-8").splitlines()
                elif use_smoke and Path("data/sample/smoke/observations.jsonl").exists():
                    lines = Path("data/sample/smoke/observations.jsonl").read_text(encoding="utf-8").splitlines()
                else:
                    st.warning("Upload a JSONL file or ensure data/sample/smoke/observations.jsonl exists.")
                    lines = []
                raw_items = [json.loads(line) for line in [line for line in lines if line.strip()][:max_rows]]
                if raw_items:
                    _, results = predict_items(raw_items, bundle=bundle, api_url=api_url)
                    summary, frame = summarize_batch(results)
                    kpis = st.columns(5)
                    kpis[0].metric("Scored", summary["total"])
                    kpis[1].metric("Within Reference", summary["within_reference"])
                    kpis[2].metric("Review Required", summary["review_required"])
                    kpis[3].metric("OOD Flagged", summary["ood_flagged"])
                    kpis[4].metric("Actionable", summary["actionable"])

                    only_review = st.checkbox("Show valuations needing review", value=False)
                    view = frame[~frame["actionable"]] if only_review else frame
                    st.dataframe(view, use_container_width=True)
                    st.download_button(
                        "Download results CSV",
                        data=frame.to_csv(index=False).encode("utf-8"),
                        file_name="bondlens_batch_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")

    with tab_audit:
        reports = load_report_artifacts()
        st.subheader("Phase 3.1 Financial Consistency & Model Selection")
        if reports["eligibility"] is not None:
            st.dataframe(reports["eligibility"], use_container_width=True)
        else:
            st.info("reports/phase3_1/eligibility.csv not found locally.")

        st.subheader("Phase 6 Serving Benchmark")
        if reports["phase6_benchmark"] is not None and {
            "end_to_end_sample_seconds",
            "under_180s_gate",
            "warm_singleton_median_ms",
            "warm_api_single_median_ms",
            "batch_scaling",
        }.issubset(reports["phase6_benchmark"]):
            bench = reports["phase6_benchmark"]
            bcols = st.columns(4)
            bcols[0].metric("End-to-End Sample", f"{bench['end_to_end_sample_seconds']:.3f}s")
            bcols[1].metric("180s Gate", "PASS" if bench["under_180s_gate"] else "FAIL")
            bcols[2].metric("Warm Single Median", f"{bench['warm_singleton_median_ms']:.2f} ms")
            bcols[3].metric("API Single Median", f"{bench['warm_api_single_median_ms']:.2f} ms")
            st.dataframe(pd.DataFrame(bench["batch_scaling"]), use_container_width=True)
        else:
            st.info("reports/phase6/performance_benchmark.json not found locally.")

        st.subheader("Phase 6 Fresh Locked Holdout Evaluation")
        if reports["phase6_holdout"] is not None and {"point_metrics", "interval_metrics", "trades_evaluated"}.issubset(
            reports["phase6_holdout"]
        ):
            holdout = reports["phase6_holdout"]
            norm = holdout["point_metrics"]["normalized"]
            hcols = st.columns(4)
            hcols[0].metric("Holdout Trades", holdout["trades_evaluated"])
            hcols[1].metric("Normalized MAE", f"{norm['mae']:.3f}")
            hcols[2].metric("Normalized RMSE", f"{norm['rmse']:.3f}")
            hcols[3].metric("OOD Review Rate", f"{holdout['interval_metrics']['0.9']['all']['review_rate']:.1%}")
            cov_rows = [
                {
                    "coverage": level,
                    "empirical_coverage": data["all"]["empirical_coverage"],
                    "coverage_gap": data["all"]["coverage_gap"],
                    "mean_width": data["all"]["mean_width"],
                    "winkler_score": data["all"]["winkler_score"],
                    "accepted_coverage": data["all"]["accepted_coverage"],
                }
                for level, data in holdout["interval_metrics"].items()
            ]
            st.dataframe(pd.DataFrame(cov_rows), use_container_width=True)
            st.subheader("Subgroup coverage gaps")
            st.caption(
                "Saved synthetic holdout results. Negative coverage gaps identify undercoverage; counts matter for interpretation."
            )
            st.dataframe(subgroup_coverage_table(holdout), use_container_width=True)
        else:
            st.info("reports/phase6_holdout/final_evaluation.json not found locally.")

        for title, img_path in (
            ("Phase 3 Model Validation", Path("reports/phase3/validation.png")),
            ("Phase 4 Calibration Diagnostics", Path("reports/phase4/calibration_diagnostics.png")),
        ):
            if img_path.exists():
                st.image(str(img_path), caption=title, use_container_width=True)


if __name__ == "__main__":
    main()

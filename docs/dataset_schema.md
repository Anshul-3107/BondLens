# Phase 2 implementation and schema

The panel contains weekly synthetic snapshots, including missing trades. The target is observed clean transaction price in USD for the contract face. Simulator truth is stored separately with latent_fair_value, hazard and issuer_risk, forbidden as model inputs.

| Fields | Type/unit | Known at cutoff | Missing policy | ML |
|---|---|---|---|---|
| bond_id, issuer_id | strings | Persistent identity | Reject | Exclude |
| sector, credit_rating | categories | Current published information | Reject | Include |
| currency | USD | Contract | Reject unsupported | Exclude constant |
| face_value | positive USD | Principal | Reject | Include |
| coupon_rate | decimal annual | Contract rate | Reject | Include |
| coupon_frequency | integer 1,2,4 | Payments/year | Reject | Include |
| issue_date, maturity_date | ISO dates parsed to date | Terms | Reject | Derived |
| valuation_date | ISO date | Cutoff before trade | Reject | Split key |
| remaining_maturity_years, bond_age_years | ACT/365F years | Date-derived | Reject inconsistent | Include |
| risk_free_rate | decimal | One-year zero rate | Reject | Include |
| curve_zero_rates | four decimals | Zero curve at 0,1,5,30 years | Reject | Include, flatten later |
| benchmark_credit_spread_bps | bp | Public market credit state | Reject | Include |
| historical_trading_volume | USD face | Prior 90-day volume | Zero if none | Include |
| historical_trade_frequency | trades/day | Prior count divided by 90 | Zero if none | Include |
| days_since_last_trade | positive integer days | Age of prior execution | Null before first trade | Include |
| last_observed_price | USD clean | Prior execution | Null before first trade | Include |
| bid_ask_spread_proxy_bps | bp | Indicative spread | Reject | Include |
| market_volatility | decimal | Public volatility state | Reject | Include |
| market_regime | normal/stress | Observable simulated state | Reject | Include |
| liquidity_category | high/moderate/severe | Diagnostic simulator grouping | Generated | Exclude |
| data_source | synthetic | Provenance | Generated | Exclude |
| observed_transaction_price | positive USD | Execution after cutoff | Null without trade | Exclude target |
| transaction_volume | positive USD face | Execution after cutoff | Null without trade | Exclude |
| baseline_price | USD clean | DCF computed by runner | Computed | Reserved for hybrid |

model_features uses an explicit allowlist. validate_panel reconstructs historical statistics from the complete panel and rejects look-ahead inconsistencies. History is updated after features are formed. Prefix reproducibility is tested across simulation horizons. Raw numeric fields reject strings, bools and nonfinite values. Missing fields fail validation.

The simulator uses persistent rates, issuer heterogeneity, correlated sector shocks, rating deterioration and configurable stress dates. A survival/recovery process generates latent value. Liquidity discounts and heteroskedastic execution noise generate observed prices. Trading probability depends on liquidity, hazard and regime. Hidden risk is unavailable to the baseline. Contract cash-flow generation is shared to preserve instrument terms, while target discounting, recovery and hidden dynamics differ.

chronological_split assigns whole timestamps approximately 60/10/15/15. Filter missing labels after splitting. Repeated identities measure future pricing of known instruments. The independent stress seed and namespace provide unfamiliar issuers. Phase 3 should additionally freeze an issuer exclusion set before fitting. Future real-data adapters require report-time joins and purging for delayed labels.

Detailed metrics, subgroup counts, hardware and date boundaries are in reports/benchmark/benchmark.json. The independent scenario is in reports/stress. Weekly timing, synthetic calibration, simplified recovery timing, no actual defaults, regular schedules and in-memory storage limit applicability. Currency metrics mix face sizes. Add normalized errors for model comparison. The explicitly requested baseline test diagnostics must not be used to tune subsequent models. Lock implementation before generating a fresh independent final evaluation seed.

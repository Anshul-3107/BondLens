# Data acquisition decision

Provisional USD scope aligns transactions with US Treasury curves. Evaluate a small authorized extract before choosing the real-data path. FINRA disseminates TRACE information and offers historical products. Inspect available bond-level history, report timestamps, correction flags, size caps, retrieval terms and redistribution rights. Public viewing alone does not establish permission to bundle a bulk dataset. Full usable transaction history and a point-in-time security master remain unconfirmed. [FINRA fixed income](https://www.finra.org/finra-data/fixed-income)

Use historical daily par yields by tenor. Preserve release timestamps or lag through the next business day when intraday availability is unknown. [Treasury archive](https://home.treasury.gov/interest-rates-data-csv-archive/)

Candidate market spread covariate is the ICE BofA corporate index OAS. Convert percentage points explicitly and verify redistribution permission. It measures index conditions. Obtain dated issuer or issue rating actions with permitted use or encode rating as unknown. Never backfill today's rating into history. [FRED spread series](https://fred.stlouisfed.org/series/BAMLC0A0CM)

Build lagged trade count, days since trade, trailing volume and dispersion using previously reported transactions. Distinguish zero activity, capped quantity and missing feed. For each source record URL, retrieval time, license, checksum, units, observation and availability times, identifier mapping and revision policy.

Mask selected later trades and all same-event derivatives. Form snapshots using information available before execution, then compare clean prices with withheld prints. Stratify by prior inactivity and stress. Execution noise, dealer side and selection toward bonds that eventually trade limit inference on permanently untraded assets.

If data rights, terms, or timestamps fail the gate, ship a clearly labeled seeded synthetic sample. Simulate persistent correlated rate factors and regime transitions, heterogeneous issuer credit shocks, sector exposures and liquidity states. Generate latent prices with nonlinear default/recovery effects and generate executions with side-dependent costs, noise and state-dependent missing trades. Hide latent factors from the estimator. Reserve later stress windows and unseen issuers. Compare DCF with competing models and report synthetic-only metrics separately. Implementation begins after Phase 1.

## Phase 2 source investigation on 2026-12-05

| Source | Features and history | Access and missing information | Decision |
|---|---|---|---|
| FINRA TRACE, https://www.finra.org/sites/default/files/AppSupportDoc/p018836.pdf | Transaction system since 2002, price/time/volume; public fact book aggregates | Historical product endpoint failed in browser tool. Complete security terms and point-in-time ratings were not obtained. Bulk rights unverified. | Aggregate publication insufficient for supervised labels. |
| FRED, https://fred.stlouisfed.org/series/BAMLC0A0CM | Daily aggregate corporate OAS in percent | Page states rolling three-year availability from April 2026 and ICE copyright restrictions. No individual bond prices or terms. | Possible future covariate with rights review. |
| Treasury, https://home.treasury.gov/interest-rates-data-csv-archive/ | Historical daily par curve CSV archive, including 1990 onward | Public download. Par yields need bootstrapping. No corporate labels or ratings. | Possible future benchmark curve source. |
| CCIL, https://www.ccilindia.com/g-sec-historical-trades | Government security trade-by-trade downloads | Historical range not verified. Commercial use requires written permission according to page. Corporate terms and ratings absent from this source. | Government data cannot supply corporate supervised labels. |
| WRDS FINRA, https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/finra/ | TRACE historical time and sales | Institutional access path, entitlement unavailable in this workspace. Redistribution unverified. | No assumed access. |

The bounded initial investigation found no complete usable public corporate training panel. All current rates, transactions and ratings are synthetic. No external financial data was downloaded. See dataset_schema.md for implemented dynamics, leakage controls, field definitions and limitations. A later real-data evaluation should mask executions, rebuild all features before execution/report cutoff and stratify by prior inactivity. Eventually traded bonds remain a selected proxy for permanently untraded instruments.

Phase 3 uses the existing synthetic panel. Public feature distributions may be audited across time, while target summaries are limited to train and validation. The validation period includes stress observations, whose robustness must be assessed separately. Optional independent validation scenarios must be declared before selection. Discrete simulation states and observed regime flags may make prediction easier than real-market data. See phase3_manual.md.

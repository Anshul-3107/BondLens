# Implemented Phase 2 conventions

Support USD fixed-rate bullet bonds with regular annual, semiannual or quarterly schedules and zero coupons. Reject odd stubs. Callable, convertible, floating-rate, amortizing and structured instruments are unsupported. Prices are currency amounts for supplied face value.

Settlement equals valuation date without business-day adjustment. Exclude same-day payments. At or after maturity return zero remaining value. Dataset snapshots must precede maturity. Generate dates backward from a fixed maturity anchor, preserving month-end dates.

ACT/365 Fixed applies to coupon accrual and discount time. Coupon = face × annual decimal coupon × actual period days / 365. Payments vary with calendar length. Accrued interest uses actual days since preceding coupon. Dirty = clean + accrued. Zero coupons have zero accrual. These conventions supersede the proposed Phase 1 30/360 and per-100 quotes.

YieldCurve accepts continuously compounded decimal zero rates with strictly increasing nonnegative tenors. Interpolate zero rates linearly. Extrapolation defaults to rejection with explicit flat-zero mode available. Negative finite rates are allowed. Treasury par curves require separate bootstrapping before use.

Discount factor = exp(-(zero_rate(t) + (credit_bps + liquidity_bps)/10000) × t). Rating spread assumptions for AAA through CCC are 35,55,85,140,260,450,800 bp plus an observable market increment. baseline_spreads accepts a configurable rating table. Liquidity premium = 0.25 × stale days + 0.3 × bid-ask proxy bp + 10/(1+historical daily trade frequency). Assume 90 stale days before first trade. These parameters are modelling assumptions.

Python floats use double precision on the tested platform. No intermediate rounding or silent price clipping. Invalid numbers and discount underflow/overflow raise errors. Reference tests use relative tolerance 1e-6 by default. Par comparison uses one ACT/365 year and zero rate log(1+coupon). General par valuation requires matching the entire coupon and discount conventions.

Phase 3 models clean price per 100 face and converts to USD at inference. DCF continues to calculate actual currency prices internally. Learned models are unconstrained and require sampled financial consistency diagnostics. See phase3_manual.md for perturbations, review handling and the limits of those checks.

Phase 4 intervals describe clean transaction prices per 100 face. Currency bounds scale by face/100. Negative finite lower bounds remain visible. Unsupported finite-sample ranks yield explicitly unbounded intervals and review status. No OOD-based interval widening or calibrated correctness probability is claimed. See uncertainty_methodology.md.

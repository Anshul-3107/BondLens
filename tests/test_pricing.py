from datetime import date
from dataclasses import replace
from math import exp, log
import pytest
from hypothesis import given, strategies as st
from src.pricing.engine import Bond, YieldCurve, cash_flows, price, price_batch


def bond(**kwargs):
    return Bond(
        **{
            **dict(
                bond_id="b",
                issuer_id="i",
                sector="Energy",
                face_value=1000,
                coupon_rate=0.05,
                coupon_frequency=2,
                issue_date=date(2023, 1, 31),
                maturity_date=date(2025, 1, 31),
            ),
            **kwargs,
        }
    )


def curve(rate=0.04):
    return YieldCurve((0, 30), (rate, rate))


def test_zero():
    instrument = bond(coupon_rate=0)
    assert price(instrument, date(2024, 1, 31), curve()).clean == pytest.approx(1000 * exp(-0.04 * 366 / 365))


@pytest.mark.parametrize("frequency", [1, 2, 4])
def test_coupon_references(frequency):
    instrument = bond(coupon_frequency=frequency)
    dates = {
        1: [date(2025, 1, 31)],
        2: [date(2024, 7, 31), date(2025, 1, 31)],
        4: [date(2024, 4, 30), date(2024, 7, 31), date(2024, 10, 31), date(2025, 1, 31)],
    }[frequency]
    previous = date(2024, 1, 31)
    expected = 0
    for day in dates:
        expected += (50 * (day - previous).days / 365 + (1000 if day == dates[-1] else 0)) * exp(
            -0.04 * (day - date(2024, 1, 31)).days / 365
        )
        previous = day
    result = price(instrument, date(2024, 1, 31), curve())
    assert result.clean == pytest.approx(expected)
    assert [day for day, _ in cash_flows(instrument, date(2024, 1, 31))] == dates


def test_par_premium_discount():
    instrument = bond(coupon_frequency=1, maturity_date=date(2024, 1, 31))
    for rate, relation in ((log(1.05), 0), (0.01, 1), (0.10, -1)):
        value = price(instrument, instrument.issue_date, curve(rate)).clean
        if relation == 0:
            assert value == pytest.approx(1000)
        else:
            assert (value - 1000) * relation > 0


def test_accrual_maturity_and_batch():
    instrument = bond()
    day = date(2024, 3, 1)
    value = price(instrument, day, curve())
    assert value.accrued == pytest.approx(50 * 30 / 365)
    assert value.dirty == pytest.approx(value.clean + value.accrued)
    request = (instrument, day, curve(), 10, 20)
    assert price_batch([request, request]) == [price(*request), price(*request)]
    assert cash_flows(instrument, instrument.maturity_date) == []
    assert price(instrument, instrument.maturity_date, curve()).dirty == 0
    assert cash_flows(bond(coupon_rate=0), date(2025, 1, 30)) == [(date(2025, 1, 31), 1000)]


@pytest.mark.parametrize(
    "change",
    [
        {"face_value": 0},
        {"face_value": -1},
        {"face_value": float("nan")},
        {"coupon_rate": float("inf")},
        {"coupon_frequency": 3},
        {"coupon_frequency": True},
        {"maturity_date": date(2022, 1, 1)},
        {"issue_date": date(2023, 2, 1)},
    ],
)
def test_invalid(change):
    with pytest.raises(ValueError):
        bond(**change)


def test_curve():
    c = YieldCurve((0, 2), (-0.02, 0.02))
    assert c.rate(1) == pytest.approx(0)
    assert c.rate(2) == 0.02
    assert price(bond(coupon_rate=0), date(2024, 1, 31), curve(-0.02)).clean > 1000
    with pytest.raises(ValueError):
        c.rate(3)
    assert YieldCurve((0, 2), (0.01, 0.02), "flat").rate(5) == 0.02
    for rates in ((float("nan"), 0), (0, float("inf"))):
        with pytest.raises(ValueError):
            YieldCurve((0, 2), rates)
    with pytest.raises(ValueError):
        price(bond(), date(2024, 1, 31), curve(-1000))


@given(st.floats(min_value=-0.02, max_value=0.15), st.floats(min_value=0.0001, max_value=0.03))
def test_monotonicity(rate, increment):
    instrument = bond()
    day = date(2024, 1, 31)
    original = price(instrument, day, curve(rate)).dirty
    assert price(instrument, day, curve(rate + increment)).dirty < original
    assert price(instrument, day, curve(rate), increment * 10000).dirty < original
    assert price(instrument, day, curve(rate), 0, increment * 10000).dirty < original

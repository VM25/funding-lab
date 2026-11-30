"""Variation margin and collateral interest of the exposure-only run: the vectorised call
arithmetic against the margin component's own, and the balances, unpaid interest and values
against the event engine on stochastic paths where both parties perform."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

import numpy as np
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    conditions,
    config_with,
    configuration,
    engine_path,
    opened,
    parameters,
    sample,
)

from marginbound.config.schema import VariationMarginTerms
from marginbound.counterparty.exposure import (
    ExposureConfiguration,
    collateral_paths,
    margin_transfers,
    netting_set_paths,
)
from marginbound.counterparty.types import CounterpartyError
from marginbound.funding.actions import variation_margin_contract
from marginbound.institution.accounts import Account, AccountType
from marginbound.margin.variation import call_for
from marginbound.simulation import (
    Component,
    PathStatus,
    RunOptions,
    StepContext,
    run_path,
    standard_components,
    standard_policy,
)

TOLERANCE = 1e-9
"""Hand-calculated cases and engine agreement, USD millions."""
FEBRUARY = dt.date(2026, 2, 1)
"""First night not paid on day 23: the payment covers the accrual months up to January."""


def _terms() -> VariationMarginTerms:
    return configuration("plain").agreement(DEALER_A).variation_margin


def _one(
    terms: VariationMarginTerms, value: float, received: float, posted: float
) -> tuple[float, float]:
    r, q = margin_transfers(terms, np.array([value]), np.array([received]), np.array([posted]))
    return float(r[0]), float(q[0])


# Hand-calculated transfers ---------------------------------------------------------------------


def test_minimum_transfer_and_rounding_cases() -> None:
    """Unrounded 0.20: no transfer. Delivery 0.2451: below the minimum on the unrounded
    amount. Delivery 0.2549: transferred as 0.26. Crossing zero (1.00 held, requirement
    -0.50): 1.00 returned and 0.50 delivered."""
    terms = _terms()
    assert _one(terms, 0.20, 0.0, 0.0) == (0.0, 0.0)
    assert _one(terms, -0.2451, 0.0, 0.0) == (0.0, 0.0)
    r, q = _one(terms, -0.2549, 0.0, 0.0)
    assert r == 0.0 and q == pytest.approx(0.26, abs=TOLERANCE)
    r, q = _one(terms, -0.50, 1.00, 0.0)
    assert r == pytest.approx(0.0, abs=TOLERANCE) and q == pytest.approx(0.50, abs=TOLERANCE)


def test_partial_return_is_rounded_down() -> None:
    terms = _terms()
    r, q = _one(terms, 0.6789, 2.00, 0.0)
    assert q == 0.0 and r == pytest.approx(2.00 - 1.32, abs=TOLERANCE)
    r, q = _one(terms, -0.6789, 0.0, 2.00)
    assert r == 0.0 and q == pytest.approx(2.00 - 1.32, abs=TOLERANCE)


def test_threshold_is_applied_towards_zero() -> None:
    terms = _terms().model_copy(update={"threshold": 1.0})
    assert _one(terms, 0.9, 0.0, 0.0) == (0.0, 0.0)
    r, q = _one(terms, 2.5, 0.0, 0.0)
    assert r == pytest.approx(1.5, abs=TOLERANCE) and q == 0.0
    r, q = _one(terms, -2.5, 0.0, 0.0)
    assert q == pytest.approx(1.5, abs=TOLERANCE) and r == 0.0


def test_vectorised_transfers_equal_the_margin_component_arithmetic() -> None:
    generator = np.random.Generator(np.random.Philox(20251231))
    for threshold in (0.0, 0.4):
        terms = _terms().model_copy(update={"threshold": threshold})
        size = 4000
        raw = generator.normal(0.0, 1.5, size)
        digits = generator.integers(1, 6, size)
        values = np.array([round(float(v), int(d)) for v, d in zip(raw, digits, strict=True)])
        balances = np.round(np.abs(generator.normal(0.0, 1.5, size)), 2)
        side = generator.integers(0, 3, size)
        received = np.where(side == 1, balances, 0.0)
        posted = np.where(side == 2, balances, 0.0)
        values[:40] = received[:40] - posted[:40] + np.linspace(-0.3, 0.3, 40)
        r, q = margin_transfers(terms, values, received, posted)
        for i in range(size):
            transfer = call_for(terms, float(values[i]), float(received[i]), float(posted[i]))
            assert r[i] == transfer.received_after
            assert q[i] == transfer.posted_after
            assert r[i] * q[i] == 0.0


def test_transfers_reject_invalid_balances() -> None:
    terms = _terms()
    with pytest.raises(CounterpartyError):
        margin_transfers(terms, np.array([1.0]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(CounterpartyError):
        margin_transfers(terms, np.array([1.0]), np.array([-1.0]), np.array([0.0]))
    with pytest.raises(CounterpartyError):
        margin_transfers(terms, np.array([np.nan]), np.array([0.0]), np.array([0.0]))


def test_collateral_rejects_bad_shapes() -> None:
    setting = ExposureConfiguration.build(configuration("reference"), parameters("reference"))
    agreement = setting.agreement(DEALER_A)
    with pytest.raises(CounterpartyError):
        collateral_paths(agreement, setting.dates, setting.overnight_rates(), np.zeros((2, 30)))
    with pytest.raises(CounterpartyError):
        collateral_paths(agreement, setting.dates, np.zeros(30), np.zeros((2, 41)))


# Reference collateral interest by formula ------------------------------------------------------


def test_unpaid_interest_is_the_accrual_on_the_balance_at_each_open() -> None:
    """``U(t) = sum_{s <= t} (Q(s-1) - R(s-1)) r_on (d_s - d_{s-1}) / 360``, less the months
    up to January paid at the cash deadline of day 23."""
    setting = ExposureConfiguration.build(configuration("reference"), parameters("reference"))
    paths = sample("reference")
    sets = netting_set_paths(setting, paths)
    rate = setting.initial.base_overnight_rate
    dates = setting.dates
    for dealer in (DEALER_A, DEALER_B):
        item = sets[dealer]
        balance = -item.collateral
        for row in range(0, 64, 9):
            january = 0.0
            february = 0.0
            for day in range(1, 41):
                start, end = dates[day - 1], dates[day]
                for night in range((end - start).days):
                    share = balance[row, day - 1] * rate / 360.0
                    if start + dt.timedelta(days=night) < FEBRUARY:
                        january += share
                    else:
                        february += share
                expected = (january if day <= 23 else 0.0) + february
                assert abs(item.unpaid_at_open[row, day] - expected) <= TOLERANCE
            assert item.unpaid_at_open[row, 0] == 0.0


# Engine agreement ------------------------------------------------------------------------------


class _Probe(Component):
    """Records, for each dealer, the netting-set value at the close, the margin balances
    after the cash receipts and the unpaid collateral interest at the open."""

    def __init__(self) -> None:
        super().__init__("exposure_probe")
        self.value: dict[tuple[str, int], float] = {}
        self.received: dict[tuple[str, int], float] = {}
        self.posted: dict[tuple[str, int], float] = {}
        self.unpaid: dict[tuple[str, int], float] = {}

    def open(self, context: StepContext) -> None:
        ledger = context.state.ledger
        for dealer in (DEALER_A, DEALER_B):
            contract = variation_margin_contract(dealer)
            owed = ledger.balance(Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract))
            owes = ledger.balance(Account(AccountType.COLLATERAL_INTEREST_PAYABLE, contract))
            self.unpaid[(dealer, context.day)] = owed - owes

    def close(self, context: StepContext) -> None:
        for dealer, value in context.state.netting_set_values().items():
            self.value[(dealer, context.day)] = value

    def cash_receipts(self, context: StepContext) -> None:
        ledger = context.state.ledger
        for dealer in (DEALER_A, DEALER_B):
            self.received[(dealer, context.day)] = ledger.balance(
                Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)
            )
            self.posted[(dealer, context.day)] = ledger.balance(
                Account(AccountType.VARIATION_MARGIN_POSTED, dealer)
            )


@pytest.mark.parametrize(("regime", "rows"), [("full", (0, 1)), ("equity_stressed", (2,))])
def test_exposure_run_equals_the_event_engine(regime: str, rows: tuple[int, ...]) -> None:
    config = configuration("reference")
    setting = ExposureConfiguration.build(config, parameters("reference"))
    paths = sample("reference", regime)
    sets = netting_set_paths(setting, paths)
    for row in rows:
        institution = opened("reference")
        probe = _Probe()
        components = [*standard_components(config, conditions("normal", config)), probe]
        record = run_path(
            institution,
            engine_path(paths, row, "reference", regime),
            standard_policy("waterfall", config),
            components,
            RunOptions(event_log=False),
        )
        assert record.status is PathStatus.VALID
        for dealer in (DEALER_A, DEALER_B):
            item = sets[dealer]
            for day in range(1, 31):
                key = (dealer, day)
                assert abs(item.value[row, day] - probe.value[key]) <= TOLERANCE
                received = item.collateral[row, day] + item.posted[row, day]
                assert abs(received - probe.received[key]) <= TOLERANCE
                assert abs(item.posted[row, day] - probe.posted[key]) <= TOLERANCE
                assert abs(item.unpaid_at_open[row, day] - probe.unpaid[key]) <= TOLERANCE
        moved = sum(1 for key, q in probe.posted.items() if q > 0.0) + sum(
            1 for key, r in probe.received.items() if r > 0.0
        )
        assert moved > 0


def test_engine_agreement_with_a_threshold_and_a_spread() -> None:
    """The agreement's own terms are honoured: a threshold of 0.30, a minimum transfer of
    0.10 and a collateral-interest spread of 0.25%."""
    base = configuration("reference")
    updates: dict[str, object] = {}
    for index in range(len(base.agreements)):
        prefix = f"agreements.{index}.variation_margin"
        updates[f"{prefix}.threshold"] = 0.30
        updates[f"{prefix}.minimum_transfer_amount"] = 0.10
        updates[f"{prefix}.interest_spread"] = 0.0025
    config = config_with(base, updates)
    setting = ExposureConfiguration.build(config, parameters("reference"))
    paths = sample("reference")
    sets = netting_set_paths(setting, paths)
    institution = opened("reference", config)
    probe = _Probe()
    components = [*standard_components(config, conditions("normal", config)), probe]
    record = run_path(
        institution,
        engine_path(paths, 3, "reference"),
        standard_policy("waterfall", config),
        components,
        RunOptions(event_log=False),
    )
    assert record.status is PathStatus.VALID
    for dealer in (DEALER_A, DEALER_B):
        item = sets[dealer]
        for day in range(1, 31):
            key = (dealer, day)
            assert abs(item.posted[3, day] - probe.posted[key]) <= TOLERANCE
            received = item.collateral[3, day] + item.posted[3, day]
            assert abs(received - probe.received[key]) <= TOLERANCE
            assert abs(item.unpaid_at_open[3, day] - probe.unpaid[key]) <= TOLERANCE

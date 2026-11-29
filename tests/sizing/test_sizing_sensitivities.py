"""First-order book of the reference configuration (synthetic parameter fixture)."""

import numpy as np
import pytest
from sizing_testing import control_config, reference_config, synthetic_parameters

from marginbound.sizing.model import prepare_book
from marginbound.sizing.sensitivities import (
    first_order_nav,
    netting_set_values,
    price_factors,
    swap_sensitivity_per_unit,
)

PER_UNIT = 0.026845634074580085 / 60.0


def test_sizing_reference_book() -> None:
    """Forwards short 20 and 10; swaps pay fixed 30 each at 0.000447427 per unit per bp;
    independent amount 3.60 and 2.10; NAV 140 - 40 = 100."""
    book = prepare_book(reference_config(), synthetic_parameters())
    assert swap_sensitivity_per_unit(synthetic_parameters()) == pytest.approx(PER_UNIT)
    np.testing.assert_allclose(book.equity_delta, [-20.0, -10.0])
    np.testing.assert_allclose(book.rate_delta_per_bp, [30.0 * PER_UNIT, 30.0 * PER_UNIT])
    np.testing.assert_allclose(book.ia_schedule, [3.6, 2.1])
    assert book.line_ids == ("T2", "T5", "T10", "EQ")
    assert book.line_node_years == (2.0, 5.0, 10.0)
    np.testing.assert_allclose(book.modified_durations, [1.9, 4.5, 8.2])
    np.testing.assert_allclose(book.ia_valuation[0], [0.98, 0.96, 0.96, 0.0])
    assert book.opening_nav == pytest.approx(100.0)
    assert book.uncommitted_cap == 60.0
    assert book.overnight == 16.0 and [t.maturity_day for t in book.terms] == [10, 20]


def test_sizing_control_book_flips_every_direction() -> None:
    """The control configuration file has every forward long and every swap receiving
    fixed, with holdings and terms unchanged."""
    reference = prepare_book(reference_config(), synthetic_parameters())
    control = prepare_book(control_config(), synthetic_parameters())
    assert control.name == "control"
    np.testing.assert_allclose(control.equity_delta, -reference.equity_delta)
    np.testing.assert_allclose(control.rate_delta_per_bp, -reference.rate_delta_per_bp)
    np.testing.assert_allclose(control.free, reference.free)
    np.testing.assert_allclose(control.repo_pool, reference.repo_pool)
    assert control.standby_limit == reference.standby_limit


def test_sizing_values_and_prices() -> None:
    """Equity 1.10 and 5-year +10 bp (2-year +20 bp, 10-year 0): forwards -2.00 and -1.00;
    swaps +30 x 0.000447427 x 10 = 0.134228 each; T2 1 - 1.9 x 0.002 = 0.9962, T5
    1 - 4.5 x 0.001 = 0.9955, T10 1, equity 1.10."""
    book = prepare_book(reference_config(), synthetic_parameters())
    ratio = np.array([1.1])
    nodes = np.array([[0.002, 0.001, 0.0]])
    values = netting_set_values(book, ratio, nodes, (2.0, 5.0, 10.0))
    swap = 30.0 * PER_UNIT * 10.0
    np.testing.assert_allclose(values, [[-2.0 + swap, -1.0 + swap]])
    prices = price_factors(book, ratio, nodes, (2.0, 5.0, 10.0))
    np.testing.assert_allclose(prices, [[0.9962, 0.9955, 1.0, 1.1]])


def test_sizing_first_order_nav_at_opening() -> None:
    book = prepare_book(reference_config(), synthetic_parameters())
    holdings = book.free + book.repo_pool + book.standby_pool + book.custodian.sum(axis=0)
    nav = first_order_nav(
        free_cash=np.array([book.opening_cash]),
        restricted_cash=np.zeros(1),
        securities=holdings[None, :],
        prices=np.ones((1, book.n_lines)),
        receivables=np.zeros(1),
        cash_collateral=np.zeros(1),
        derivative_values=np.zeros((1, 2)),
        margin_balance=np.zeros((1, 2)),
        debt=np.array([book.repo_principal]),
    )
    assert nav[0] == pytest.approx(book.opening_nav)

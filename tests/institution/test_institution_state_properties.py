"""Properties of the institutional state on generated market paths."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st
from institution_settings import TOLERANCE, open_reference

from marginbound.institution.inventory import FREE, REPO_POOL, Location
from marginbound.institution.positions import EventPosition
from marginbound.institution.reconciliation import reconcile
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.market.state import step

NODE_CHANGE = st.floats(min_value=-0.005, max_value=0.005, allow_nan=False)
DAY_MOVE = st.tuples(
    st.lists(NODE_CHANGE, min_size=8, max_size=8),
    st.floats(min_value=-0.10, max_value=0.10, allow_nan=False),
    st.floats(min_value=0.0, max_value=0.01, allow_nan=False),
)
TRANSFER = st.tuples(
    st.sampled_from(("pledge", "release")),
    st.sampled_from(("T2", "T5", "T10")),
    st.floats(min_value=0.01, max_value=1.0, allow_nan=False),
)


def _line_values(values: dict[tuple[str, Location], float]) -> dict[str, float]:
    totals: dict[str, list[float]] = {}
    for (line, _), value in values.items():
        totals.setdefault(line, []).append(value)
    return {line: math.fsum(parts) for line, parts in totals.items()}


@settings(max_examples=40, deadline=None)
@given(
    moves=st.lists(DAY_MOVE, min_size=1, max_size=12),
    transfers=st.lists(TRANSFER, min_size=12, max_size=12),
)
def test_reconciliation_holds_and_transfers_leave_nav_unchanged(
    moves: list[tuple[list[float], float, float]],
    transfers: list[tuple[str, str, float]],
) -> None:
    """Daily node changes within +-50 bp, equity log-returns within +-10% and an overnight
    add-on up to 1%: reconciliation passes after every revaluation with a zero attribution
    residual; a pledge to or release from the repo pool between revaluations changes no
    ledger balance, no NAV and no line value, only locations."""
    state = open_reference().state
    market = state.market_state
    for day, ((node_changes, innovation, addon), transfer) in enumerate(
        zip(moves, transfers, strict=False), start=1
    ):
        kind, line, fraction = transfer
        source, destination = (FREE, REPO_POOL) if kind == "pledge" else (REPO_POOL, FREE)
        available = state.inventory.unflagged(line, source)
        if available > 0.0:
            nav = state.nav()
            balances = dict(state.ledger.balances())
            values = _line_values(dict(state.value_by_line_and_location()))
            state.inventory.move(
                day,
                EventPosition.SECURITIES_TOP_UPS,
                line,
                available * fraction,
                source,
                destination,
                "collateral transfer",
            )
            assert state.nav() == nav
            assert dict(state.ledger.balances()) == balances
            moved = _line_values(dict(state.value_by_line_and_location()))
            for name, value in values.items():
                assert math.isclose(moved[name], value, rel_tol=0.0, abs_tol=TOLERANCE)
            assert reconcile(state, market).passed
        receive_coupons(state, day)
        market = step(market, node_changes, innovation, state.grid.date_of(day), 0.0, addon)
        revalue(state, market, day)
        report = reconcile(state, market)
        assert report.passed
        assert abs(report.attribution_residual) <= TOLERANCE
        assert abs(report.nav_change - math.fsum(report.attribution.values())) <= TOLERANCE

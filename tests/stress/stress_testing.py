"""Shared helpers of the stress and research tests.

Settings are those of ``counterparty_testing``: the reference configuration at the
calibrated as-of inputs, with the shipped regime and lattice files.

* ``lattice`` and ``regimes`` are the shipped funding lattice and regimes.
* ``stochastic_cell`` and ``flat_cell`` build typical cells of the reference fund.
* ``run_reference_block`` runs the event engine on a block of paths of a role under a
  regime, covariance regime, law and standard policy, and returns each path's summary row
  with its full record and policy, as a small runner of the study does. It is the
  reference against which faster engines and runners compare.
* ``summaries_identical`` compares two summary arrays byte for byte (NaN equal to NaN).
* ``hand_record`` builds a short path record by hand for exact checks of the summary.

Other test folders import this module after putting this folder on the import path:

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

    from stress_testing import run_reference_block, stochastic_cell
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    reference_config,
    reference_parameters,
)
from funding_testing import funding_lattice, funding_regimes
from simulation_testing import variation_margin

from marginbound.calibration.parameters import DistributionName
from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import RegimeSet
from marginbound.institution.opening import open_institution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.market.paths import configured_market_model, market_states, simulate
from marginbound.simulation.obligations import ObligationRecord, ObligationStatus
from marginbound.simulation.records import (
    DailyRecord,
    FailureRecord,
    PathRecord,
    PathStatus,
)
from marginbound.simulation.standard import (
    run_standard,
    scenario_conditions,
    standard_policy,
)
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    FundingRegimeRef,
    MarketShock,
    PathRole,
    role_block,
)
from marginbound.stress.storage import npy_bytes
from marginbound.stress.summary import PathSummary, SummaryArray, summarise, summary_array

ROOT = Path(__file__).resolve().parents[2]

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "LENDER",
    "ROOT",
    "BlockRun",
    "flat_cell",
    "hand_record",
    "lattice",
    "reference_config",
    "reference_parameters",
    "regimes",
    "run_reference_block",
    "stochastic_cell",
    "summaries_identical",
]


def lattice() -> FundingLattice:
    """The shipped funding lattice."""
    return funding_lattice()


def regimes() -> RegimeSet:
    """The shipped funding regimes."""
    return funding_regimes()


def stochastic_cell(
    policy: str = "waterfall",
    regime: str = "severe",
    covariance: str = "equity_stressed",
    law: str = "student_t",
    standby_limit: float = 5.0,
    configuration: str = REFERENCE_CONFIGURATION,
) -> Cell:
    """A stochastic cell of the reference fund."""
    return Cell(
        configuration,
        FundingRegimeRef(regime),
        standby_limit,
        policy,
        covariance=covariance,
        law=law,
    )


def flat_cell(
    policy: str = "waterfall", regime: str = "normal", standby_limit: float = 5.0
) -> Cell:
    """The flat-market cell of the reference fund under a funding regime."""
    return Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef(regime),
        standby_limit,
        policy,
        shock=MarketShock.flat(),
    )


@dataclass(frozen=True)
class BlockRun:
    """Engine runs of a block of paths.

    Attributes:
        summaries: Summary array, one row per path in order.
        rows: The same rows.
        records: Path records.
        policies: The policy instance of each path.
        opening_nav: NAV of the opened institution.
        beyond: Day-indexed beyond-range flags of each path.
    """

    summaries: SummaryArray
    rows: tuple[PathSummary, ...]
    records: tuple[PathRecord, ...]
    policies: tuple[object, ...]
    opening_nav: float
    beyond: tuple[tuple[bool, ...], ...]


def run_reference_block(
    regime: str,
    covariance: str,
    policy: str,
    *,
    role: PathRole = PathRole.FINAL,
    start: int = 0,
    count: int = 4,
    law: DistributionName | None = "student_t",
    standby_limit: float | None = None,
) -> BlockRun:
    """Run the reference fund on paths ``start .. start + count - 1`` of a role under a
    funding regime, covariance regime, law and standard policy, each path from a freshly
    opened institution with a fresh policy, and summarise every path."""
    config = reference_config()
    parameters = reference_parameters()
    model = configured_market_model(config, parameters, covariance, law)
    paths = simulate(model, role_block(role, start, count))
    conditions = scenario_conditions(
        config, regime, regimes=regimes(), lattice=lattice(), standby_limit=standby_limit
    )
    rows: list[PathSummary] = []
    records: list[PathRecord] = []
    policies: list[object] = []
    flags: list[tuple[bool, ...]] = []
    opening_nav = 0.0
    for index in range(count):
        opened = open_institution(config, parameters)
        opening_nav = opened.state.nav()
        chosen = standard_policy(policy, config, parameters=parameters)
        record = run_standard(opened, market_states(model, paths, index), conditions, chosen)
        beyond = tuple(bool(v) for v in paths.beyond_range[index])
        rows.append(
            summarise(
                record,
                path_id=int(paths.path_ids[index]),
                opening_nav=opening_nav,
                beyond_range=beyond,
                policy=chosen,
            )
        )
        records.append(record)
        policies.append(chosen)
        flags.append(beyond)
    return BlockRun(
        summary_array(rows),
        tuple(rows),
        tuple(records),
        tuple(policies),
        opening_nav,
        tuple(flags),
    )


def summaries_identical(first: SummaryArray, second: SummaryArray) -> bool:
    """True when two summary arrays are byte for byte identical."""
    return npy_bytes(first) == npy_bytes(second)


def _daily(
    day: int,
    free_cash: float,
    nav: float,
    *,
    overdue: Sequence[str] = (),
    failure_day: bool = False,
    post_failure: bool = False,
    attribution: dict[str, float] | None = None,
) -> DailyRecord:
    date = dt.date(2026, 1, 1) + dt.timedelta(days=day)
    return DailyRecord(
        day=day,
        date=date,
        mark_date=date,
        free_cash=free_cash,
        total_assets=nav,
        total_liabilities=0.0,
        nav=nav,
        attribution=attribution or {},
        obligations_due=(),
        obligations_paid=(),
        obligations_unpaid=(),
        failure_day=failure_day,
        post_failure=post_failure,
        insolvent=nav <= 0.0,
        obligations_overdue=tuple(overdue),
    )


def hand_record(*, fail: bool) -> PathRecord:
    """A four-day path record built by hand.

    Free cash 10, 8, 9, 7 and NAV 100, 98, 101, 97 at the closes of days 1 to 4, opening
    NAV 100; a variation-margin call of 3.00 to dealer A is overdue at the end of day 2.
    Funding cost 0.01 on each day and a transaction cost 0.002 on day 3. With ``fail`` a
    variation-margin call of 2.50 fails on day 3 with 0.75 unmet and NAV 101 at the
    deadline, day 4 is post-failure (free cash 7, NAV 97) and survival is 3 days;
    otherwise the horizon is day 4 and the path survives.
    """
    overdue = variation_margin("vm-2", 2, DEALER_A, 3.0)
    failing = variation_margin("vm-3", 3, DEALER_A, 2.5)
    costs = {"funding_cost": -0.01}
    days = [
        _daily(1, 10.0, 100.0, attribution=costs),
        _daily(2, 8.0, 98.0, overdue=("vm-2",), attribution=costs),
        _daily(3, 9.0, 101.0, failure_day=fail, attribution={**costs, "transaction_cost": -0.002}),
        _daily(4, 7.0, 97.0, post_failure=fail, attribution=costs),
    ]
    obligations = (
        ObligationRecord(
            overdue,
            0,
            Moment(2, EventPosition.NOTIFICATIONS),
            ObligationStatus.PAID,
            Moment(3, EventPosition.CASH_DEADLINE),
            3.0,
            0,
            False,
            Moment(2, EventPosition.CASH_DEADLINE),
        ),
        ObligationRecord(
            failing,
            1,
            Moment(3, EventPosition.NOTIFICATIONS),
            ObligationStatus.FAILED if fail else ObligationStatus.PAID,
            Moment(3, EventPosition.CASH_DEADLINE),
            2.5,
            0,
            False,
        ),
    )
    failure = (
        FailureRecord(
            day=3,
            date=dt.date(2026, 1, 4),
            position=EventPosition.CASH_DEADLINE,
            obligation="vm-3",
            kind=failing.kind,
            counterparty=DEALER_A,
            amount=2.5,
            unmet_amount=0.75,
            free_cash=1.75,
            free_inventory_value=0.0,
            nav=101.0,
        )
        if fail
        else None
    )
    return PathRecord(
        status=PathStatus.LIQUIDITY_FAILURE if fail else PathStatus.VALID,
        horizon_days=4,
        survival_days=3 if fail else 4,
        censored=not fail,
        failure=failure,
        daily=tuple(days),
        obligations=obligations,
        actions=(),
        error=None,
        events=None,
        reconciliation_runs=4,
        reconciliation_checks=40,
        reconciliation_violations=0,
        first_insolvent_day=None,
    )

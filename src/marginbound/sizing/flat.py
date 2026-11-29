"""Flat-market outcomes over the funding lattice and flat-path labels of simulation cells.

The market does not move. Every point of the lattice file is run: its coordinates, time
profile and cost mapping are those of ``marginbound.sizing.funding``. The standby limit of
each point replaces the configured limit.

A failure on the flat path is a contractual result: its day, obligation and unmet amount
are reported, and the stochastic incidence of the same cell is still estimated. A
simulation cell is labelled a flat-path failure when the same configuration, funding
terms and policy fail on the flat path; it is labelled a deterministic boundary only when
every simulated path of the cell fails.
"""

from __future__ import annotations

from dataclasses import dataclass

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import FundConfig
from marginbound.sizing.funding import FundingScenario, LatticePoint, lattice_points
from marginbound.sizing.model import (
    DEFAULT_OPTIONS,
    Deadline,
    Policy,
    SizingOptions,
    prepare_book,
    run_model,
)
from marginbound.sizing.paths import flat_paths
from marginbound.sizing.sensitivities import SizingBook, SizingError


@dataclass(frozen=True, slots=True)
class FlatFailure:
    """Liquidity failure on the flat path.

    Attributes:
        day: Failure day.
        deadline: ``securities`` or ``cash``.
        obligation: Obligation class.
        counterparty: Counterparty of the obligation.
        detail: Tranche of a term repayment, otherwise ``None``.
        unmet: Unmet amount, USD millions.
    """

    day: int
    deadline: str
    obligation: str
    counterparty: str
    detail: str | None
    unmet: float


def flat_failure(
    book: SizingBook,
    scenario: FundingScenario,
    policy: Policy,
    *,
    received_margin_restricted: bool = False,
) -> FlatFailure | None:
    """Failure of a book on the flat path, or ``None`` when it survives the horizon."""
    outcome = run_model(
        book,
        flat_paths(book.horizon_days),
        scenario,
        policy,
        received_margin_restricted=received_margin_restricted,
    )
    if not outcome.failed[0]:
        return None
    key = outcome.obligations[int(outcome.obligation[0])]
    return FlatFailure(
        day=int(outcome.failure_day[0]),
        deadline=Deadline(int(outcome.deadline[0])).label,
        obligation=key.obligation.value,
        counterparty=key.counterparty,
        detail=key.detail or None,
        unmet=float(outcome.unmet[0]),
    )


@dataclass(frozen=True, slots=True)
class FlatOutcome:
    """Flat-market outcome of one configuration, policy and lattice point.

    ``failed`` is False and the failure fields are empty when no failure occurs.
    """

    config: str
    policy: Policy
    point: LatticePoint
    failed: bool
    day: int | None
    deadline: str | None
    obligation: str | None
    counterparty: str | None
    detail: str | None
    unmet: float | None


def flat_outcome_for_book(
    book: SizingBook,
    lattice: FundingLattice,
    point: LatticePoint,
    policy: Policy,
    *,
    received_margin_restricted: bool = False,
) -> FlatOutcome:
    """Flat-market outcome of a book whose standby limit is that of the point.

    Raises:
        SizingError: If the book's standby limit differs from the point's.
    """
    if book.standby_limit != point.standby_limit:
        raise SizingError("the book's standby limit must be that of the lattice point")
    failure = flat_failure(
        book,
        point.scenario(lattice),
        policy,
        received_margin_restricted=received_margin_restricted,
    )
    if failure is None:
        return FlatOutcome(book.name, policy, point, False, None, None, None, None, None, None)
    return FlatOutcome(
        config=book.name,
        policy=policy,
        point=point,
        failed=True,
        day=failure.day,
        deadline=failure.deadline,
        obligation=failure.obligation,
        counterparty=failure.counterparty,
        detail=failure.detail,
        unmet=failure.unmet,
    )


def flat_lattice(
    config: FundConfig,
    parameters: ParameterFile,
    lattice: FundingLattice,
    policy: Policy,
    *,
    points: tuple[LatticePoint, ...] | None = None,
    options: SizingOptions = DEFAULT_OPTIONS,
) -> tuple[FlatOutcome, ...]:
    """Flat-market outcome at every lattice point, or at ``points``.

    The standby limit of each point replaces the configured limit and any limit in the
    options.
    """
    selected = lattice_points(lattice) if points is None else points
    books: dict[float, SizingBook] = {}
    results: list[FlatOutcome] = []
    for point in selected:
        if point.standby_limit not in books:
            books[point.standby_limit] = prepare_book(
                config,
                parameters,
                SizingOptions(
                    received_margin_restricted=options.received_margin_restricted,
                    standby_limit=point.standby_limit,
                    renewal_notice_days=options.renewal_notice_days,
                ),
            )
        results.append(
            flat_outcome_for_book(
                books[point.standby_limit],
                lattice,
                point,
                policy,
                received_margin_restricted=options.received_margin_restricted,
            )
        )
    return tuple(results)


FLAT_PATH_FAILURE = "flat-path failure"
NO_FLAT_PATH_FAILURE = "no failure on the flat path"
DETERMINISTIC_BOUNDARY = "deterministic boundary: every simulated path fails"


@dataclass(frozen=True, slots=True)
class CellLabel:
    """Flat-path label of a simulation cell.

    Attributes:
        flat_path_failure: Whether the cell's configuration, funding terms and policy fail
            on the flat path.
        flat: The flat-path failure, or ``None``.
        deterministic_boundary: Whether every simulated path of the cell fails.
        statement: Wording of the label.
    """

    flat_path_failure: bool
    flat: FlatFailure | None
    deterministic_boundary: bool
    statement: str


def label_cell(flat: FlatFailure | None, failures: int, paths: int) -> CellLabel:
    """Label of a cell from its flat-path failure and its simulated failure count.

    Raises:
        SizingError: If the counts are inconsistent.
    """
    if paths < 1 or not 0 <= failures <= paths:
        raise SizingError(f"invalid counts: {failures} failures in {paths} paths")
    boundary = failures == paths
    if flat is None:
        statement = NO_FLAT_PATH_FAILURE
    else:
        statement = (
            f"{FLAT_PATH_FAILURE} on day {flat.day} at the {flat.deadline} deadline: "
            f"{flat.obligation} to {flat.counterparty}"
            + (f" ({flat.detail})" if flat.detail else "")
            + f", {flat.unmet:.4f} unmet"
        )
    if boundary:
        statement = f"{statement}; {DETERMINISTIC_BOUNDARY}"
    return CellLabel(
        flat_path_failure=flat is not None,
        flat=flat,
        deterministic_boundary=boundary,
        statement=statement,
    )


def cell_label(
    book: SizingBook,
    scenario: FundingScenario,
    policy: Policy,
    *,
    failures: int,
    paths: int,
    received_margin_restricted: bool = False,
) -> CellLabel:
    """Flat-path label of a simulation cell with ``failures`` failing paths in ``paths``."""
    flat = flat_failure(
        book, scenario, policy, received_margin_restricted=received_margin_restricted
    )
    return label_cell(flat, failures, paths)

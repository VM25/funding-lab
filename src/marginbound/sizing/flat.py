"""Flat-market outcomes over the funding lattice.

The market does not move. Every point of the lattice file is run: its coordinates, time
profile and cost mapping are those of ``marginbound.sizing.funding``. The standby limit of
each point replaces the configured limit.

A failure on the flat path is a deterministic boundary of the contract terms, not an
estimate of market risk.
"""

from __future__ import annotations

from dataclasses import dataclass

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import FundConfig
from marginbound.sizing.funding import LatticePoint, lattice_points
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
    outcome = run_model(
        book,
        flat_paths(book.horizon_days),
        point.scenario(lattice),
        policy,
        received_margin_restricted=received_margin_restricted,
    )
    if not outcome.failed[0]:
        return FlatOutcome(book.name, policy, point, False, None, None, None, None, None, None)
    key = outcome.obligations[int(outcome.obligation[0])]
    return FlatOutcome(
        config=book.name,
        policy=policy,
        point=point,
        failed=True,
        day=int(outcome.failure_day[0]),
        deadline=Deadline(int(outcome.deadline[0])).label,
        obligation=key.obligation.value,
        counterparty=key.counterparty,
        detail=key.detail or None,
        unmet=float(outcome.unmet[0]),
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

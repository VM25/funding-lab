"""Flat-market outcomes over the funding lattice.

The market does not move. A lattice point fixes, from the onset day: the overnight
rollover fraction on the onset day (full rollover after it), the repo haircut (from the
day after onset), uncommitted availability, term renewal, the independent-amount
multiplier (notified on the onset day, effective after the agreement's notice period) and
the standby limit. The lattice carries no sale-cost dimension; sale costs follow the
haircut level: 5% normal, 7% stressed, 10% severe, as in the named regimes.

A failure on the flat path is a deterministic boundary of the contract terms, not an
estimate of market risk.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import CostLevel, FundConfig, FundingRegime
from marginbound.sizing.model import (
    DEFAULT_OPTIONS,
    BufferRestore,
    Deadline,
    FundingScenario,
    Policy,
    SizingOptions,
    prepare_book,
    run_model,
)
from marginbound.sizing.paths import flat_paths
from marginbound.sizing.sensitivities import SizingBook, SizingError

OVERNIGHT_ROLLOVER: Final = (1.0, 0.5, 0.25, 0.0)
REPO_HAIRCUT: Final = (0.05, 0.07, 0.10)
UNCOMMITTED_AVAILABILITY: Final = (1.0, 0.0)
TERM_RENEWAL: Final = (True, False)
IA_MULTIPLIER: Final = (1.0, 1.5)
STANDBY_LIMIT: Final = (0.0, 5.0)
DEFAULT_ONSET_DAY: Final = 5
COST_BY_HAIRCUT: Final = {0.05: CostLevel.NORMAL, 0.07: CostLevel.STRESSED, 0.10: CostLevel.SEVERE}


@dataclass(frozen=True, slots=True)
class LatticePoint:
    """One point of the funding lattice."""

    overnight_rollover: float
    repo_haircut: float
    uncommitted_availability: float
    term_renewal: bool
    ia_multiplier: float
    standby_limit: float

    @property
    def label(self) -> str:
        """Compact identifier, for example rho0.5-h7-k0-renew-m1-s5."""
        return (
            f"rho{self.overnight_rollover:g}-h{round(self.repo_haircut * 100):d}"
            f"-k{self.uncommitted_availability:g}-{'renew' if self.term_renewal else 'norenew'}"
            f"-m{self.ia_multiplier:g}-s{self.standby_limit:g}"
        )

    def cost_level(self) -> CostLevel:
        """Sale-cost level of the point."""
        try:
            return COST_BY_HAIRCUT[self.repo_haircut]
        except KeyError:
            raise SizingError(f"no sale-cost level for a haircut of {self.repo_haircut}") from None

    def scenario(self, onset_day: int, ia_notice_days: int) -> FundingScenario:
        """Funding scenario of the point."""
        return FundingScenario(
            name=self.label,
            onset_day=onset_day,
            overnight_rollover_onset=self.overnight_rollover,
            overnight_rollover_after=1.0,
            term_renewal=self.term_renewal,
            uncommitted_availability=self.uncommitted_availability,
            repo_haircut=self.repo_haircut,
            haircut_lag_days=1,
            liquidation_cost=self.cost_level(),
            ia_multiplier=self.ia_multiplier,
            ia_lag_days=ia_notice_days,
        )


def lattice_points() -> tuple[LatticePoint, ...]:
    """All 192 lattice points, overnight rollover varying slowest."""
    return tuple(
        LatticePoint(*values)
        for values in itertools.product(
            OVERNIGHT_ROLLOVER,
            REPO_HAIRCUT,
            UNCOMMITTED_AVAILABILITY,
            TERM_RENEWAL,
            IA_MULTIPLIER,
            STANDBY_LIMIT,
        )
    )


def regime_point(regime: FundingRegime, standby_limit: float) -> LatticePoint:
    """Lattice point of a named funding regime."""
    return LatticePoint(
        overnight_rollover=regime.overnight_rollover_onset,
        repo_haircut=regime.repo_haircut,
        uncommitted_availability=regime.uncommitted_availability,
        term_renewal=regime.term_renewal,
        ia_multiplier=regime.ia_multiplier,
        standby_limit=standby_limit,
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
    point: LatticePoint,
    policy: Policy,
    *,
    onset_day: int = DEFAULT_ONSET_DAY,
    ia_notice_days: int = 1,
    received_margin_restricted: bool = False,
    buffer_restore: BufferRestore = BufferRestore.BORROW_FIRST,
) -> FlatOutcome:
    """Flat-market outcome of a book whose standby limit is that of the point."""
    if book.standby_limit != point.standby_limit:
        raise SizingError("the book's standby limit must be that of the lattice point")
    outcome = run_model(
        book,
        flat_paths(book.horizon_days),
        point.scenario(onset_day, ia_notice_days),
        policy,
        received_margin_restricted=received_margin_restricted,
        buffer_restore=buffer_restore,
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
    policy: Policy,
    *,
    points: tuple[LatticePoint, ...] | None = None,
    onset_day: int = DEFAULT_ONSET_DAY,
    options: SizingOptions = DEFAULT_OPTIONS,
) -> tuple[FlatOutcome, ...]:
    """Flat-market outcome at every lattice point.

    The standby limit of each point replaces the configured limit and any limit in the
    options.
    """
    selected = lattice_points() if points is None else points
    ia_notice = max(
        agreement.independent_amount.multiplier_notice_days for agreement in config.agreements
    )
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
                    right_way_control=options.right_way_control,
                    buffer_restore=options.buffer_restore,
                ),
            )
        results.append(
            flat_outcome_for_book(
                books[point.standby_limit],
                point,
                policy,
                onset_day=onset_day,
                ia_notice_days=ia_notice,
                received_margin_restricted=options.received_margin_restricted,
                buffer_restore=options.buffer_restore,
            )
        )
    return tuple(results)

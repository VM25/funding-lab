"""The declared design of the study: the headline cells and quantities, the resilience
cells and their path counts, and the searched reverse-stress families, each declared once.

Everything here is fixed before any principal run and does not depend on simulated
outcomes. ``marginbound.stress.study`` builds the complete list of work from these
declarations; the claim register reads the same declarations to tell computed subjects
from subjects not computed by design.

**Headline cells.** H1: reference configuration, tightened funding, rate-stressed
covariance. H2: reference, severe funding, rate-stressed covariance. H3: 6.4x leverage,
tightened funding, rate-stressed covariance. H4: reference, tightened funding, full-sample
covariance. All with Student-t innovations and the reference standby limit of USD 5
million.

**Headline quantities** of each headline cell: failure incidence under each policy, the
restricted mean survival time, the 5% quantile of the daily minimum headroom, and the
paired difference in incidence between the waterfall and buffer policies.

**Resilience cells.** Twenty-two cells of configuration, funding regime and covariance
regime under the never-sells, waterfall, buffer and borrowed-buffer policies on identical
paths: 8,000 paths in each headline cell as three independent seed blocks of 4,000, 2,000
and 2,000; 4,000 in the cash-20 cell under tightened funding; 2,000 in every other cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    COVARIANCE_REGIMES,
    FUNDING_REGIMES,
    OPTIMISED_POLICY,
    PRIMARY_LAW,
    RAMP_LENGTHS,
    REFERENCE_CONFIGURATION,
    RULE_DECISION_POLICIES,
    STANDBY_REFERENCE,
    STOCHASTIC_POLICIES,
    Cell,
    CellError,
    FundingRegimeRef,
)

LEVERAGED_CONFIGURATION: Final = "lev64-cash10"
"""The 6.4x configuration at the reference cash buffer."""
CASH_TWENTY_CONFIGURATION: Final = "lev14-cash20"
"""The reference leverage with opening free cash of USD 20 million."""

RESILIENCE_POLICIES: Final = STOCHASTIC_POLICIES[:4]
"""Policies of every resilience cell, on identical paths: never sells, waterfall, buffer
and borrowed buffer."""
PAIRED_HEADLINE_POLICIES: Final = ("waterfall", "buffer")
"""Base and other policy of the headline paired difference in incidence."""
TERM_POLICIES: Final = ("waterfall", "buffer")
"""Policies of the contract-term design."""
TAIL_LAW_POLICIES: Final = ("no_sales", "waterfall", "buffer")
"""Policies of the tail-law design."""
INTERACTION_POLICIES: Final = ("waterfall", "buffer")
"""Policies of the forced-default arm of the interaction design."""


@dataclass(frozen=True, slots=True)
class ResiliencePoint:
    """A resilience cell without its policy.

    Attributes:
        configuration: Grid identifier.
        regime: Funding regime.
        covariance: Covariance regime.
    """

    configuration: str
    regime: str
    covariance: str

    def __post_init__(self) -> None:
        if self.configuration not in CONFIGURATION_FAMILY:
            raise CellError(f"{self.configuration!r} is not a configuration of the family")
        if self.regime not in FUNDING_REGIMES or self.covariance not in COVARIANCE_REGIMES:
            raise CellError("a resilience point names a funding and a covariance regime")

    def cell(self, policy: str, *, law: str = PRIMARY_LAW) -> Cell:
        """The stochastic cell of the point under a policy, at the reference standby limit
        and terms."""
        return Cell(
            self.configuration,
            FundingRegimeRef(self.regime),
            STANDBY_REFERENCE,
            policy,
            covariance=self.covariance,
            law=law,
        )

    @property
    def key(self) -> tuple[str, str, str]:
        """Configuration, regime and covariance."""
        return (self.configuration, self.regime, self.covariance)


HEADLINE_CELLS: Final[tuple[tuple[str, ResiliencePoint], ...]] = (
    ("H1", ResiliencePoint(REFERENCE_CONFIGURATION, "tightened", "rate_stressed")),
    ("H2", ResiliencePoint(REFERENCE_CONFIGURATION, "severe", "rate_stressed")),
    ("H3", ResiliencePoint(LEVERAGED_CONFIGURATION, "tightened", "rate_stressed")),
    ("H4", ResiliencePoint(REFERENCE_CONFIGURATION, "tightened", "full")),
)
"""The four headline cells, declared in advance, by label."""
HEADLINE: Final[dict[str, ResiliencePoint]] = dict(HEADLINE_CELLS)
"""Headline cells by label."""

CELL_HEADLINE_QUANTITIES: Final = (
    "failure_incidence",
    "restricted_mean_survival",
    "min_headroom_q05",
)
"""Headline quantities of each policy of a headline cell."""
PAIRED_HEADLINE_QUANTITY: Final = "incidence_difference"
"""Headline paired difference in incidence between the waterfall and buffer policies."""
HEADLINE_QUANTITIES: Final = (*CELL_HEADLINE_QUANTITIES, PAIRED_HEADLINE_QUANTITY)
"""Declared headline quantities of the convergence check and the calibration spread."""
HEADROOM_QUANTILE: Final = 0.05
"""Level of the headline quantile of the daily minimum headroom."""

HEADLINE_BLOCK_PATHS: Final = (4_000, 2_000, 2_000)
"""Independent seed blocks of a headline cell, in path order."""
CASH_TWENTY_TIGHTENED_PATHS: Final = 4_000
"""Paths of the cash-20 resilience cell under tightened funding."""
RESILIENCE_PATHS: Final = 2_000
"""Paths of every other resilience cell."""


def _resilience_points() -> tuple[ResiliencePoint, ...]:
    reference = tuple(
        ResiliencePoint(REFERENCE_CONFIGURATION, regime, cov)
        for regime in FUNDING_REGIMES
        for cov in COVARIANCE_REGIMES
    )
    leveraged = (
        *(ResiliencePoint(LEVERAGED_CONFIGURATION, r, "rate_stressed") for r in FUNDING_REGIMES),
        ResiliencePoint(LEVERAGED_CONFIGURATION, "tightened", "full"),
        ResiliencePoint(LEVERAGED_CONFIGURATION, "tightened", "equity_stressed"),
    )
    others = tuple(
        ResiliencePoint(cfg, regime, "rate_stressed")
        for cfg in ("lev24-cash10", "lev44-cash10", "lev14-cash5", CASH_TWENTY_CONFIGURATION)
        for regime in ("tightened", "severe")
    )
    return (*reference, *leveraged, *others)


RESILIENCE_POINTS: Final = _resilience_points()
"""The 22 resilience cells, in the order of the design."""
RESILIENCE_COMPUTED: Final[frozenset[tuple[str, str, str]]] = frozenset(
    p.key for p in RESILIENCE_POINTS
)
"""Configuration, regime and covariance of the 22 resilience cells."""
RESILIENCE_GRID: Final = tuple(
    (cfg, regime, cov)
    for cfg in CONFIGURATION_FAMILY
    for regime in FUNDING_REGIMES
    for cov in COVARIANCE_REGIMES
)
"""Every configuration, funding regime and covariance regime: the 54 cells of the earlier
grid, of which the 22 above are computed."""


def headline_label(point: ResiliencePoint) -> str | None:
    """Label of a headline cell; None for another resilience cell."""
    for label, headline in HEADLINE_CELLS:
        if headline == point:
            return label
    return None


def resilience_blocks(point: ResiliencePoint) -> tuple[int, ...]:
    """Seed blocks of a resilience cell: the three blocks of a headline cell, 4,000 paths
    for the cash-20 cell under tightened funding, 2,000 otherwise."""
    if headline_label(point) is not None:
        return HEADLINE_BLOCK_PATHS
    if point.configuration == CASH_TWENTY_CONFIGURATION and point.regime == "tightened":
        return (CASH_TWENTY_TIGHTENED_PATHS,)
    return (RESILIENCE_PATHS,)


TAIL_LAW_PATHS: Final[dict[str, int]] = {"H1": 2_000, "H2": 4_000, "H3": 4_000, "H4": 2_000}
"""Paths of the Gaussian runs of each headline cell."""
INTERACTION_PATHS: Final = 2_000
"""Paths of each arm of the interaction design."""
INTERACTION_COVARIANCES: Final = ("full", "rate_stressed")
INTERACTION_FUNDING: Final = ("normal", "tightened")
INTERACTION_DEALER: Final = "dealer_a"
"""The dealer whose default is forced."""
INTERACTION_PRESET: Final = "medium"
"""Intensity preset of the forced-default arm (2% a year)."""
INTERACTION_BETAS: Final = (0.0, 1.0)
"""Dependence parameter: 0 primary, 1 the sensitivity."""
OPTIMISED_HEADLINES: Final = ("H1", "H2", "H3")
"""Headline cells of the optimised-policy comparison."""
OPTIMISED_COST_POINT: Final = ResiliencePoint(REFERENCE_CONFIGURATION, "normal", "full")
"""Cell of the optimised policy's cost and terminal-liquidity sample."""
SENSITIVITY_PATHS: Final = 500
"""Paths of each paired optional-sensitivity run in H1."""
SENSITIVITY_POLICIES: Final = ("waterfall", "buffer")
"""Policies of the paired optional-sensitivity runs."""

SEARCH_SCOPES: Final = ("lattice", "named")
"""Scopes of a reverse-stress search family: the lattice-wide frontier (every lattice
point) or the named lattice points."""
SEARCH_FAMILIES: Final = tuple(
    (cfg, policy, ramp, scope)
    for cfg in CONFIGURATION_FAMILY
    for policy in STOCHASTIC_POLICIES
    for ramp in RAMP_LENGTHS
    for scope in SEARCH_SCOPES
)
"""Every configuration, policy, ramp length and scope of a reverse-stress search."""
FRONTIER_POLICIES: Final = ("waterfall", "buffer")
"""Policies of the lattice-wide frontier on the reference with the 5-day ramp."""
FIVE_DAY_RAMP: Final = 5
ONE_DAY_RAMP: Final = 1
NAMED_SEARCH_POLICIES: Final = RESILIENCE_POLICIES
"""Policies searched at the named points of every configuration with the 5-day ramp."""
ONE_DAY_CONFIGURATIONS: Final = (REFERENCE_CONFIGURATION, LEVERAGED_CONFIGURATION)
"""Configurations searched with the 1-day ramp, and with the rolling-horizon policy."""
TERM_SEARCH_POINTS: Final = ("tightened", "severe")
"""Named points of the contract-term searches."""


def search_family_computed(configuration: str, policy: str, ramp: int, scope: str) -> bool:
    """Whether the design searches a family: the lattice-wide frontier of the reference
    with the 5-day ramp for the waterfall and buffer policies; the named points of every
    configuration with the 5-day ramp for the never-sells and rule policies; the named
    points of the reference and 6.4x configurations with the 1-day ramp for the rule
    policies, and with the 5-day ramp for the rolling-horizon policy.

    Raises:
        CellError: If the scope is unknown.
    """
    if scope not in SEARCH_SCOPES:
        raise CellError(f"unknown search scope {scope!r}")
    if scope == "lattice":
        return (
            configuration == REFERENCE_CONFIGURATION
            and ramp == FIVE_DAY_RAMP
            and policy in FRONTIER_POLICIES
        )
    if policy == OPTIMISED_POLICY:
        return ramp == FIVE_DAY_RAMP and configuration in ONE_DAY_CONFIGURATIONS
    if ramp == FIVE_DAY_RAMP:
        return policy in NAMED_SEARCH_POLICIES
    return policy in RULE_DECISION_POLICIES and configuration in ONE_DAY_CONFIGURATIONS


__all__ = [
    "CASH_TWENTY_CONFIGURATION",
    "CASH_TWENTY_TIGHTENED_PATHS",
    "CELL_HEADLINE_QUANTITIES",
    "FIVE_DAY_RAMP",
    "FRONTIER_POLICIES",
    "HEADLINE",
    "HEADLINE_BLOCK_PATHS",
    "HEADLINE_CELLS",
    "HEADLINE_QUANTITIES",
    "HEADROOM_QUANTILE",
    "INTERACTION_BETAS",
    "INTERACTION_COVARIANCES",
    "INTERACTION_DEALER",
    "INTERACTION_FUNDING",
    "INTERACTION_PATHS",
    "INTERACTION_POLICIES",
    "INTERACTION_PRESET",
    "LEVERAGED_CONFIGURATION",
    "NAMED_SEARCH_POLICIES",
    "ONE_DAY_CONFIGURATIONS",
    "ONE_DAY_RAMP",
    "OPTIMISED_COST_POINT",
    "OPTIMISED_HEADLINES",
    "PAIRED_HEADLINE_POLICIES",
    "PAIRED_HEADLINE_QUANTITY",
    "RESILIENCE_COMPUTED",
    "RESILIENCE_GRID",
    "RESILIENCE_PATHS",
    "RESILIENCE_POINTS",
    "RESILIENCE_POLICIES",
    "SEARCH_FAMILIES",
    "SEARCH_SCOPES",
    "SENSITIVITY_PATHS",
    "SENSITIVITY_POLICIES",
    "TAIL_LAW_PATHS",
    "TAIL_LAW_POLICIES",
    "TERM_POLICIES",
    "TERM_SEARCH_POINTS",
    "ResiliencePoint",
    "headline_label",
    "resilience_blocks",
    "search_family_computed",
]

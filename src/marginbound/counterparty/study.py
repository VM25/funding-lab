"""Counterparty study pipeline: one path from a fund configuration and the calibrated
parameters to exposure, default timing and the integrated run with dealer defaults.

``CounterpartyModel.build`` fixes, for one covariance regime and innovation law:

1. the market model on the configuration's grid (horizon and close-out extension), whose
   day 0 is the opened institution's market state;
2. the exposure-only configuration of the same grid, as-of state and overnight add-ons;
3. under the Student-t, the stored distress table of the regime;
4. the frozen scale curve ``a_k(t)`` of each dealer's intensity preset and ``beta``, from
   calibration set 0 (sets 1 to 9 for the calibration uncertainty; the terminal-only
   constant scale for comparison only). Scales are never re-solved on production paths.

``CounterpartyModel.simulate`` then computes on a block of paths, every quantity keyed by
the global path identifier so that nothing depends on the block, chunk or order:

* the market paths, from the market stream;
* the exposure-only netting-set paths (value, collateral, margin posted, unpaid interest,
  equity exposure), where both parties perform and nothing defaults;
* the distress index ``Z_t`` from the path without any default-contingent move;
* each dealer's intensity ``lambda_k(t) = a_k(t) exp(beta_k Z_{t-1})``, step default
  probability and cumulative intensity;
* each dealer's unit-exponential threshold from its own stream, the same for every
  ``beta``, and its unconditional default day, the first day on which the cumulative
  intensity reaches the threshold.

From these, ``CounterpartyPaths.close_out`` gives close-out exposure for a close-out
period and default-contingent move, which the estimators combine with the intensities
(expected credit loss, default-weighted exposure, the dependence measure, joint default);
``run_integrated`` runs one path of the institution through the event engine with the
standard components, the dealer-default component and the path's default schedule; and
``paired_default_effect`` runs both arms of the conditional-on-default design (a forced
default of one dealer and the same path with that dealer's intensity set to zero) and
estimates the conditional probability and the paired effect with their standard errors,
effective sample size and event counts, and counts separately the liquidity failures with
an unmet amount below ``SMALL_UNMET_AMOUNT``. ``spread_over_calibration_sets`` evaluates
any of these estimators on the same paths with the frozen curves of each calibration set,
which propagates the uncertainty of the scales to the headline quantities.

Units: USD millions; intensities per year (ACT/365); rates and probabilities as decimals.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.calibration.parameters import DistributionName, ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.counterparty.calibrate import (
    DEFAULT_DIRECTORY,
    load_distress_table,
    load_scale_curve,
    load_terminal_curve,
)
from marginbound.counterparty.distress import DistressTable, distress_index
from marginbound.counterparty.estimators import (
    BATCH_COUNT,
    SMALL_UNMET_AMOUNT,
    CalibrationSpread,
    DefaultEffect,
    SelfNormalisedEstimate,
    calibration_spread,
    conditional_effect,
    conditional_estimate,
    path_outcome,
)
from marginbound.counterparty.exposure import ExposureConfiguration, netting_set_paths
from marginbound.counterparty.jump import DefaultContingentMove
from marginbound.counterparty.sampling import (
    ArmOutcomes,
    ConditionalDefaults,
    DefaultDraws,
    ThresholdSet,
    arm_outcomes,
    sample_conditional_defaults,
    sample_defaults,
)
from marginbound.counterparty.types import (
    DEALERS,
    CloseOutExposure,
    CounterpartyError,
    CounterpartyTimeline,
    DefaultSchedule,
    DistressIndex,
    IntensityPaths,
    IntensityPreset,
    NettingSetPaths,
    ScaleCurve,
    close_out_exposure,
    intensity_paths,
    intensity_preset,
)
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.opening import open_institution
from marginbound.market.paths import (
    MarketModel,
    MarketPaths,
    configured_market_model,
    market_states,
    simulate,
)
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState
from marginbound.market.streams import CALIBRATION_SET_COUNT, ROOT_SEED, PathBlock
from marginbound.simulation.records import PathRecord, PathStatus
from marginbound.simulation.standard import DefaultPathRun, run_with_defaults

ROWS_PER_CHUNK: Final = 10_000
"""Paths whose market paths and netting sets are computed together."""


class ScaleChoice(StrEnum):
    """Which frozen scale of a case drives the intensity."""

    MATCHED = "matched"
    """Day-by-day scale matched to the target survival curve: the production scale."""
    TERMINAL_ONLY = "terminal_only"
    """One constant scale matched at day 30 only: a comparison, never a result."""


@dataclass(frozen=True, slots=True)
class DealerIntensity:
    """Intensity assumption of one dealer: a synthetic preset and the dependence parameter.

    Attributes:
        dealer: Dealer identifier.
        preset: Intensity preset (target ``lambda*``).
        beta: Dependence parameter on the declared grid.
    """

    dealer: str
    preset: IntensityPreset
    beta: float

    @classmethod
    def of(cls, dealer: str, preset: str | IntensityPreset, beta: float) -> DealerIntensity:
        """Assumption from a preset name or preset."""
        chosen = preset if isinstance(preset, IntensityPreset) else intensity_preset(preset)
        return cls(dealer, chosen, float(beta))


def frozen_curve(
    law: DistributionName,
    regime: str,
    assumption: DealerIntensity,
    *,
    calibration_set: int = 0,
    choice: ScaleChoice = ScaleChoice.MATCHED,
    directory: Path = DEFAULT_DIRECTORY,
) -> ScaleCurve:
    """Frozen scale curve of a dealer's assumption from the stored calibration.

    Raises:
        CounterpartyError: If the calibration set is out of range or the terminal-only
            scale is asked of another set than 0.
        CalibrationRunError: If the stored calibration lacks the case.
    """
    if not 0 <= calibration_set < CALIBRATION_SET_COUNT:
        raise CounterpartyError(f"calibration set must be in 0..{CALIBRATION_SET_COUNT - 1}")
    if choice is ScaleChoice.TERMINAL_ONLY:
        if calibration_set != 0:
            raise CounterpartyError("the terminal-only scale is solved on calibration set 0")
        return load_terminal_curve(
            law, regime, assumption.preset, assumption.beta, directory=directory
        )
    return load_scale_curve(
        law,
        regime,
        assumption.preset,
        assumption.beta,
        calibration_set=calibration_set,
        directory=directory,
    )


@dataclass(frozen=True, slots=True)
class CounterpartyModel:
    """Everything fixed before any production path is drawn.

    Attributes:
        configuration: Fund configuration.
        parameters: Calibrated parameter file.
        market: Market model of the regime and law.
        exposure: Exposure-only configuration on the same grid and add-ons.
        timeline: Business days and year fractions of the analysis.
        table: Stored distress table of the regime under the Student-t; None under the
            Gaussian.
        assumptions: Intensity assumption of each dealer.
        curves: Frozen scale curve of each dealer.
        choice: Which frozen scale the curves are.
        root_seed: Root seed of every stream.
        directory: Directory of the stored intensity calibration.
    """

    configuration: FundConfig
    parameters: ParameterFile
    market: MarketModel
    exposure: ExposureConfiguration
    timeline: CounterpartyTimeline
    table: DistressTable | None
    assumptions: Mapping[str, DealerIntensity]
    curves: Mapping[str, ScaleCurve]
    choice: ScaleChoice
    root_seed: int = ROOT_SEED
    directory: Path = DEFAULT_DIRECTORY

    @classmethod
    def build(
        cls,
        configuration: FundConfig,
        parameters: ParameterFile,
        assumptions: Sequence[DealerIntensity],
        *,
        regime: str = "full",
        law: DistributionName | None = None,
        calibration_set: int = 0,
        choice: ScaleChoice = ScaleChoice.MATCHED,
        directory: Path = DEFAULT_DIRECTORY,
        overnight_addon: Sequence[float] | None = None,
        root_seed: int = ROOT_SEED,
    ) -> CounterpartyModel:
        """Model of a regime and law with the frozen scales of the dealers' assumptions.

        Args:
            configuration: Fund configuration.
            parameters: Calibrated parameter file.
            assumptions: Intensity assumption of each dealer, at most one per dealer.
            regime: Covariance regime.
            law: Innovation law; the parameter file's adopted law when None.
            calibration_set: Calibration set of the frozen scales, 0 for production.
            choice: Day-by-day matched scale, or the terminal-only comparison.
            directory: Directory of the stored intensity calibration.
            overnight_addon: Funding-spread add-on on each grid day; zero when None.
            root_seed: Root seed of every stream.

        Raises:
            CounterpartyError: If an assumption names a dealer twice or a dealer without an
                agreement, or the inputs are inconsistent.
            CalibrationRunError: If the stored calibration lacks a file or a case.
        """
        dealers = [item.dealer for item in assumptions]
        if not dealers or len(set(dealers)) != len(dealers):
            raise CounterpartyError("one intensity assumption per dealer, at least one")
        agreements = {agreement.dealer_id for agreement in configuration.agreements}
        unknown = sorted(set(dealers) - agreements)
        if unknown:
            raise CounterpartyError(f"no agreement with {', '.join(unknown)}")
        market = configured_market_model(
            configuration, parameters, regime, law, overnight_addon=overnight_addon
        )
        exposure = ExposureConfiguration.from_model(
            configuration, market, sofr_spread_from_parameters(parameters)
        )
        table = (
            load_distress_table(regime, directory=directory) if market.law == "student_t" else None
        )
        if table is not None and not table.matches(market):
            raise CounterpartyError("the stored distress table belongs to another model")
        curves = {
            item.dealer: frozen_curve(
                market.law,
                regime,
                item,
                calibration_set=calibration_set,
                choice=choice,
                directory=directory,
            )
            for item in assumptions
        }
        return cls(
            configuration=configuration,
            parameters=parameters,
            market=market,
            exposure=exposure,
            timeline=exposure.timeline(),
            table=table,
            assumptions={item.dealer: item for item in assumptions},
            curves=curves,
            choice=choice,
            root_seed=root_seed,
            directory=directory,
        )

    def with_calibration_set(self, calibration_set: int) -> CounterpartyModel:
        """The same model with the frozen curves of another calibration set.

        Raises:
            CounterpartyError: If the set is out of range, or another set than 0 is asked of
                the terminal-only scale.
            CalibrationRunError: If the stored calibration lacks the set.
        """
        curves = {
            dealer: frozen_curve(
                self.law,
                self.regime,
                item,
                calibration_set=calibration_set,
                choice=self.choice,
                directory=self.directory,
            )
            for dealer, item in self.assumptions.items()
        }
        return replace(self, curves=curves)

    def with_curves(
        self, assumptions: Sequence[DealerIntensity], curves: Mapping[str, ScaleCurve]
    ) -> CounterpartyModel:
        """The same market and exposure model with other dealers' assumptions and frozen
        curves (another ``beta``, preset or calibration set).

        Raises:
            CounterpartyError: If the curves and assumptions differ in dealers, or a curve
                belongs to another law, regime, target or ``beta``.
        """
        given = {item.dealer: item for item in assumptions}
        if set(given) != set(curves) or not given:
            raise CounterpartyError("one curve per assumed dealer")
        for dealer, curve in curves.items():
            item = given[dealer]
            if (curve.law, curve.regime) != (self.market.law, self.market.regime):
                raise CounterpartyError(f"the curve of {dealer} is of another law or regime")
            if curve.annual_intensity != item.preset.annual_intensity or curve.beta != item.beta:
                raise CounterpartyError(f"the curve of {dealer} is of another case")
        return replace(self, assumptions=given, curves=dict(curves))

    @property
    def law(self) -> DistributionName:
        """Innovation law."""
        return self.market.law

    @property
    def regime(self) -> str:
        """Covariance regime."""
        return self.market.regime

    @property
    def dealers(self) -> tuple[str, ...]:
        """Dealers with an intensity assumption, in the order given."""
        return tuple(self.assumptions)

    def distress(self, paths: MarketPaths) -> DistressIndex:
        """Distress index of market paths of this model, from the paths without any
        default-contingent move."""
        return distress_index(paths, self.market, self.table)

    def intensities(self, distress: DistressIndex) -> dict[str, IntensityPaths]:
        """Each dealer's intensity from its frozen curve and the distress index."""
        return {
            dealer: intensity_paths(dealer, curve, distress, self.timeline)
            for dealer, curve in self.curves.items()
        }

    def thresholds(self, block: PathBlock) -> ThresholdSet:
        """Default thresholds of every dealer of the book on a block, from their own
        streams; the same for every ``beta``, preset and policy."""
        dealers = tuple(d for d in DEALERS if d in self.assumptions) + tuple(
            d for d in self.assumptions if d not in DEALERS
        )
        return ThresholdSet.for_block(block, dealers, root_seed=self.root_seed)

    def simulate(self, block: PathBlock, *, exposures: bool = True) -> CounterpartyPaths:
        """Market paths, exposure, distress index, intensities, thresholds and default
        days of a block of paths.

        Args:
            block: Paths, by purpose and local index.
            exposures: Compute the exposure-only netting-set paths.

        Raises:
            CounterpartyError: If the block is empty.
        """
        if block.count < 1:
            raise CounterpartyError("a block of at least one path")
        market = simulate(self.market, block, root_seed=self.root_seed)
        netting: dict[str, NettingSetPaths] | None = None
        if exposures:
            netting = netting_set_paths(self.exposure, market, chunk_size=ROWS_PER_CHUNK)
        distress = self.distress(market)
        intensities = self.intensities(distress)
        thresholds = self.thresholds(block)
        draws = sample_defaults(tuple(intensities.values()), thresholds)
        return CounterpartyPaths(
            model=self,
            block=block,
            market=market,
            distress=distress,
            intensities=intensities,
            thresholds=thresholds,
            defaults=draws,
            netting_sets=netting,
        )


@dataclass(frozen=True, slots=True)
class CounterpartyPaths:
    """The quantities of one block of paths, row ``i`` for path ``block.path_ids[i]``.

    Attributes:
        model: The model that produced them.
        block: The paths.
        market: Market paths, without any default-contingent move.
        distress: Distress index.
        intensities: Each dealer's intensity.
        thresholds: Each dealer's default threshold.
        defaults: Each dealer's unconditional default day.
        netting_sets: Exposure-only netting-set paths by dealer; None when not computed.
    """

    model: CounterpartyModel
    block: PathBlock
    market: MarketPaths
    distress: DistressIndex
    intensities: Mapping[str, IntensityPaths]
    thresholds: ThresholdSet
    defaults: DefaultDraws
    netting_sets: Mapping[str, NettingSetPaths] | None

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return self.block.count

    def close_out(
        self, dealer: str, margin_period: int | None = None, move: float = 0.0
    ) -> CloseOutExposure:
        """Close-out exposure of a dealer's netting set for a default on each day, with
        its agreement's close-out terms and the close-out period ``M`` of a sensitivity.

        Raises:
            CounterpartyError: If the netting sets were not computed or the dealer has
                none.
        """
        if self.netting_sets is None:
            raise CounterpartyError("the exposure-only netting sets were not computed")
        if dealer not in self.netting_sets:
            raise CounterpartyError(f"no netting set of {dealer!r}")
        timing = self.model.exposure.timing(dealer, margin_period)
        return close_out_exposure(
            self.netting_sets[dealer], timing, self.model.timeline.horizon, move
        )

    def states(self, row: int) -> tuple[MarketState, ...]:
        """Market states of a row for the event engine, day 0 to the last grid day,
        without any default-contingent move."""
        return market_states(self.model.market, self.market, row)

    def schedule(self, row: int) -> DefaultSchedule:
        """Unconditional default schedule of a row."""
        return self.defaults.schedule(row)

    def conditional(self, dealer: str) -> ConditionalDefaults:
        """Defaults of a dealer forced conditional on occurring within the horizon, with
        the weights ``F_n``, on the same threshold stream.

        Raises:
            CounterpartyError: If the dealer has no intensity.
        """
        if dealer not in self.intensities:
            raise CounterpartyError(f"no intensity of {dealer!r}")
        return sample_conditional_defaults(self.intensities[dealer], self.thresholds)

    def with_model(self, model: CounterpartyModel) -> CounterpartyPaths:
        """The same market paths, exposure, distress index and thresholds with the
        intensities and default days of another model of the same market (another
        calibration set, ``beta`` or preset).

        Raises:
            CounterpartyError: If the model is of another market model or another set of
                dealers.
        """
        if model.market is not self.model.market or set(model.dealers) != set(self.model.dealers):
            raise CounterpartyError("the model must share the market model and the dealers")
        intensities = model.intensities(self.distress)
        draws = sample_defaults(tuple(intensities.values()), self.thresholds)
        return replace(self, model=model, intensities=intensities, defaults=draws)

    def others(self, dealer: str) -> DefaultDraws | None:
        """Unconditional defaults of the dealers other than ``dealer``; None when there
        are none."""
        kept = [d for d in self.defaults.dealers if d != dealer]
        if not kept:
            return None
        return DefaultDraws(
            self.defaults.path_ids,
            {d: self.defaults.days[d] for d in kept},
            {d: self.defaults.thresholds[d] for d in kept},
        )


def run_integrated(
    paths: CounterpartyPaths,
    row: int,
    conditions: FundingConditions,
    policy: str,
    *,
    schedule: DefaultSchedule | None = None,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    move: float | DefaultContingentMove = 0.0,
    shifted_states: Sequence[MarketState] | None = None,
) -> DefaultPathRun:
    """Run one path of the institution through the event engine with the standard
    components of a funding scenario, a fresh standard policy and the dealer-default
    component.

    Args:
        paths: The block the path belongs to.
        row: Row of the path in the block.
        conditions: Funding conditions of the scenario.
        policy: Name of a standard policy; a fresh policy is built for the path.
        schedule: Default schedule; the path's unconditional schedule when None.
        margin_period: Close-out period ``M`` of a sensitivity.
        recovery_rate: Recovery rate of a sensitivity.
        move: Default-contingent move ``J``, applied to the closes of each default day
            and after.
        shifted_states: Market states that already carry the move for ``schedule`` (as
            the paired design supplies them); the move is then not applied again.

    Raises:
        CounterpartyError: If the row is outside the block.
    """
    if not 0 <= row < paths.n_paths:
        raise CounterpartyError(f"row {row} is outside the block of {paths.n_paths} paths")
    model = paths.model
    chosen = paths.schedule(row) if schedule is None else schedule
    opened = open_institution(model.configuration, model.parameters)
    if shifted_states is not None:
        return run_with_defaults(
            opened,
            shifted_states,
            conditions,
            policy,
            chosen,
            margin_period=margin_period,
            recovery_rate=recovery_rate,
        )
    return run_with_defaults(
        opened,
        paths.states(row),
        conditions,
        policy,
        chosen,
        margin_period=margin_period,
        recovery_rate=recovery_rate,
        default_move=move,
    )


type Outcome = Callable[[PathRecord], float]
"""Outcome of a path run: a finite number for a financial status, NaN otherwise."""


def spread_over_calibration_sets(
    paths: CounterpartyPaths,
    estimate: Callable[[CounterpartyPaths], float],
    sets: Sequence[int] | None = None,
) -> CalibrationSpread:
    """Spread of an estimator across the intensity calibration sets: ``estimate`` on the
    same production paths with the frozen curves of each set, set 0 the production curve.

    Any headline estimator can be passed, for example the expected credit loss or the
    dependence measure of a netting set, or the conditional probability or paired effect of
    ``paired_default_effect``, which runs the engine again for each set.

    Args:
        paths: Production paths.
        estimate: The estimator, from paths to a number.
        sets: Calibration sets; every set of the stored calibration when None.

    Raises:
        CounterpartyError: If no set is given.
        CalibrationRunError: If the stored calibration lacks a set.
    """
    chosen = tuple(range(CALIBRATION_SET_COUNT)) if sets is None else tuple(sets)
    if not chosen:
        raise CounterpartyError("at least one calibration set")
    values = {k: estimate(paths.with_model(paths.model.with_calibration_set(k))) for k in chosen}
    return calibration_spread(values)


@dataclass(frozen=True, slots=True)
class PairedDefaultResult:
    """Conditional-on-default design for one dealer on a block of paths.

    Attributes:
        dealer: Dealer whose default is forced.
        sample: Forced default days and weights ``F_n``.
        arms: Outcomes of the forced-default and no-default arms, row by row.
        conditional: Conditional mean of the outcome given a default within the horizon,
            self-normalised over the forced-default arm.
        effect: Paired effect of the default with its market-selection component.
        move: Default-contingent move ``J``.
        small_failures_with_default: Paths whose forced-default run is a liquidity failure
            with an unmet amount below ``SMALL_UNMET_AMOUNT``; they are among the failures
            of the estimates and counted here as well.
        small_failures_without_default: The same in the no-default arm.
    """

    dealer: str
    sample: ConditionalDefaults
    arms: ArmOutcomes
    conditional: SelfNormalisedEstimate
    effect: DefaultEffect
    move: float
    small_failures_with_default: int = 0
    small_failures_without_default: int = 0


def paired_default_effect(
    paths: CounterpartyPaths,
    dealer: str,
    conditions: FundingConditions,
    policy: str,
    *,
    outcome: Outcome = path_outcome,
    move: float = 0.0,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    keep_other_defaults: bool = True,
    batches: int = BATCH_COUNT,
    bounds: tuple[float, float] | None = (0.0, 1.0),
) -> PairedDefaultResult:
    """Run both arms of the conditional-on-default design on every path of a block and
    estimate the conditional outcome and the paired effect of the dealer's default.

    The forced default day uses ``U = F_n (1 - exp(-E))`` on the dealer's threshold
    stream; the other arm sets the dealer's intensity to zero. Both arms use the same
    market path and the same weights ``F_n``; each carries the move of its own schedule.
    With ``keep_other_defaults`` the other dealers keep their unconditional defaults in
    both arms.

    Raises:
        CounterpartyError: If the dealer has no intensity or the estimators cannot be
            formed (for example too few paths for the batches).
    """
    sample = paths.conditional(dealer)
    others = paths.others(dealer) if keep_other_defaults else None
    level = DefaultContingentMove(move)
    small: dict[tuple[int, bool], bool] = {}

    def run(schedule: DefaultSchedule, states: tuple[MarketState, ...]) -> float:
        if schedule.path_id is None:
            raise CounterpartyError("a schedule of the paired design names its path")
        row = paths.market.row(schedule.path_id)
        result = run_integrated(
            paths,
            row,
            conditions,
            policy,
            schedule=schedule,
            margin_period=margin_period,
            recovery_rate=recovery_rate,
            shifted_states=states,
        )
        forced = schedule.default_day(dealer) is not None
        small[(schedule.path_id, forced)] = _small_failure(result.record)
        return outcome(result.record)

    arms = arm_outcomes(sample, paths.states, run, move=level, others=others)
    ids = [int(i) for i in np.asarray(sample.path_ids)]
    small_without = sum(small[(i, False)] for i in ids)
    small_with = sum(small.get((i, True), small[(i, False)]) for i in ids)
    conditional = conditional_estimate(
        sample, arms.with_default, batches=batches, bounds=bounds, move=level.move
    )
    effect = conditional_effect(
        sample,
        arms.with_default,
        arms.without_default,
        batches=batches,
        bounds=bounds,
        move=level.move,
    )
    return PairedDefaultResult(
        dealer, sample, arms, conditional, effect, level.move, small_with, small_without
    )


def _small_failure(record: PathRecord) -> bool:
    """True for a liquidity failure with an unmet amount below ``SMALL_UNMET_AMOUNT``."""
    failure = record.failure
    return (
        record.status is PathStatus.LIQUIDITY_FAILURE
        and failure is not None
        and failure.unmet_amount < SMALL_UNMET_AMOUNT
    )


__all__ = [
    "ROWS_PER_CHUNK",
    "CounterpartyModel",
    "CounterpartyPaths",
    "DealerIntensity",
    "Outcome",
    "PairedDefaultResult",
    "ScaleChoice",
    "frozen_curve",
    "paired_default_effect",
    "run_integrated",
    "spread_over_calibration_sets",
]

"""Parallel runner of the study: paths in worker processes, summaries streamed to storage,
fixed path plans, paired arms, resumption, throughput, projections and progress.

**Paths.** ``run_block`` runs the paths of one block for one set of resolved inputs: each
path from a freshly opened institution with a fresh policy, through the standard
components of the funding scenario and, for a cell with dealer defaults, the dealer-default
component, and summarises it. Every path runs to the horizon: the engine's option to end a
path at its first failure is never used, because the summaries need the whole path. Market
paths come from the keyed streams, so path ``n`` is identical whatever block, chunk, worker
or order computes it, and every cell run on the same identifiers sees identical market
paths and default thresholds: policy and contract-term comparisons are paired by
construction. The Gaussian and Student-t laws draw the same normals for the same
identifier, so a Gaussian arm on the identifiers of a Student-t arm is paired with it.
Defaults:

* unconditional: every dealer defaults on the first day its cumulative intensity reaches
  its threshold;
* forced (the default arm of the paired design): the dealer defaults on its forced day
  given a default within the horizon, and the path carries the weight ``F_n``; on a path
  with zero weight no default can be forced and the path runs without it, contributing
  nothing to weighted quantities;
* suppressed: the same paths and weights, the dealer's intensity zero.

A path that raises is recorded with a non-financial status (input errors as invalid input,
optimiser errors as optimiser error, anything else as computational error) and the run goes
on; it is never dropped. A deterministic scenario is one path with identifier ``-1``.

**Function boundary.** ``run_many`` runs one configuration, policy and set of regimes on an
explicit list of path identifiers in a process pool and returns the summaries in
identifier order; ``run_paired`` runs several arms (policies, contract-term variants,
standby limits, default designs or innovation laws) on the same identifiers. Results are
byte-identical whatever the number of workers, the block size or the order in which blocks
complete.

**Study runner.** ``StudyRunner`` computes the cells of design groups, each cell once
however many groups hold it. Every stochastic cell is given its plans in advance
(``sampling.PathPlan``): a block plan ``[0, N)`` in seed blocks, or a selection of explicit
identifiers. A plan may also be deferred: it names the plans of other cells it needs and is
resolved, once, when they are complete (a targeted paired sample drawn from a reference
cell's stored summaries, or the conditional extension of a variant to every path of the
cell). A resolved plan is stored with the cell and a resumed run reuses it unchanged.

Paths are computed in pieces of ``piece_paths`` paths, the unit of parallel work; a worker
stores its piece atomically and the coordinator assembles the pieces of a chunk of
``CHUNK_PATHS`` paths into the chunk file and removes them. A resumed run computes exactly
the pieces that are missing, and its chunk files are byte-identical to an uninterrupted
run whatever the worker count, piece size or order. When a cell is complete, the precision
each figure achieves is recorded with it: the incidence of every plan and seed block and
the paired difference of every contrast on their common identifiers.

Every cell and group may carry a budget in machine seconds (worker-seconds); a cell not
finished when its budget, or its group's, is spent is recorded as not computed, never
filled. **Throughput** is measured per piece: paths per second per worker, the occupancy of
the workers and the parallel speed-up over the single-process cost per path. ``Projection``
gives the remaining machine and wall time of pending work, and an optional ``Guard`` stops
a session whose projected total wall time, measured after its first minutes, exceeds a
limit.

The coordinator alone writes cell states (``plan.<name>``, ``timing``, ``status``,
``faults``, ``precision``), the progress file (at least every
``PROGRESS_INTERVAL_SECONDS`` while work runs), a record of the session's measured
throughput and, when its inputs are given, the run manifest.
"""

from __future__ import annotations

import concurrent.futures as cf
import heapq
import io
import itertools
import math
import multiprocessing
import os
import random
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import DistributionName, ParameterFile
from marginbound.config.grid import GridError
from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import ConfigError, FundConfig, RegimeSet
from marginbound.counterparty.sampling import NO_DEFAULT as NO_DEFAULT_DAY
from marginbound.counterparty.study import CounterpartyModel, DealerIntensity
from marginbound.counterparty.types import DefaultSchedule
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.opening import open_institution
from marginbound.market.paths import (
    MarketModel,
    configured_market_model,
    market_states,
    simulate,
)
from marginbound.market.state import MarketState
from marginbound.market.streams import ROOT_SEED, PathBlock, purpose_of
from marginbound.policies.optimised import ROLLING_HORIZON, RollingHorizonSettings
from marginbound.policies.rules import UncommittedForecast
from marginbound.reporting.manifest import Envelope, RunManifest
from marginbound.simulation.engine import RunOptions
from marginbound.simulation.errors import InvalidInputError, OptimiserError
from marginbound.simulation.policy import Policy
from marginbound.simulation.records import ErrorRecord, PathStatus
from marginbound.simulation.standard import (
    run_standard,
    run_with_defaults,
    scenario_conditions,
    standard_policy,
)
from marginbound.stress.cells import (
    DEALERS,
    DETERMINISTIC_PATH_ID,
    NO_DEFAULT,
    PRIMARY_LAW,
    Cell,
    CellError,
    CellResolver,
    Contrast,
    DefaultDesign,
    DefaultMode,
    DesignGroup,
    PathRole,
    differing_fields,
)
from marginbound.stress.sampling import (
    PRINCIPAL_PLAN,
    PathPlan,
    SamplingError,
    paired_precision,
    plan_precision,
)
from marginbound.stress.storage import (
    CHUNK_PATHS,
    PROGRESS_INTERVAL_SECONDS,
    ChunkSpan,
    GroupStatus,
    Progress,
    ProgressGroup,
    ProgressState,
    StorageError,
    StudyStore,
    atomic_write_bytes,
    chunk_spans,
    now_iso,
    npy_bytes,
)
from marginbound.stress.summary import (
    NOT_RECORDED,
    STATUS_CODES,
    SUMMARY_SCHEMA_VERSION,
    PathSummary,
    SummaryArray,
    SummaryError,
    check_summary,
    empty_summary,
    numerical_failure_mask,
    summarise,
    summary_array,
)

IntArray = npt.NDArray[np.int64]

SCENARIO_SUFFIX: Final = "_scenario"
"""Suffix of the cost class of a deterministic cell."""
PRIOR_SECONDS_PER_PATH: Final[Mapping[str, float]] = {
    "rule": 0.065,
    ROLLING_HORIZON: 0.55,
    f"rule{SCENARIO_SUFFIX}": 0.065,
    f"{ROLLING_HORIZON}{SCENARIO_SUFFIX}": 0.55,
}
"""Machine seconds a 30-day path on one process, by cost class: the upper ends of the
costs measured before the study (45 to 65 ms under a rule policy, 0.44 to 0.55 s under the
rolling-horizon policy), for stochastic paths and for the single path of a deterministic
cell. Used for estimates until the run has measured its own, and as the single-process
cost of the parallel speed-up."""
PIECE_PATHS: Final = 250
"""Paths of a piece of work by default; divides ``CHUNK_PATHS``."""
PATH_OPTIONS: Final = RunOptions(event_log=False, stop_at_failure=False)
"""Engine options of every path run: no event log, and every path runs to the horizon."""
GUARD_MEASURE_SECONDS: Final = 300.0
"""Elapsed seconds after which the guard measures throughput and projects the run."""
GUARD_LIMIT_SECONDS: Final = 13_380.0
"""Largest projected wall time of a whole run, 3 hours 43 minutes."""
RUN_RECORD_KIND: Final = "study_run"
"""Kind of the unpublished record of a session's throughput."""
STATE_TIMING: Final = "timing"
STATE_STATUS: Final = "status"
STATE_FAULTS: Final = "faults"
STATE_PRECISION: Final = "precision"
PLAN_STATE_PREFIX: Final = "plan."
"""Prefix of the state that stores a cell's plan, followed by the plan's name."""
WORKER_CACHE_SIZE: Final = 16
"""Resolved cell inputs a worker keeps."""
MESSAGE_LIMIT: Final = 400
"""Characters of an exception message kept in a fault."""
DETERMINISTIC_PIECE: Final = "deterministic"
"""Name of the single piece of work of a deterministic cell."""

_STATUS_NAMES: Final = tuple(str(status) for status in STATUS_CODES)
_INPUT_ERRORS: Final = (InvalidInputError, CellError, ConfigError, GridError)
_PLAN_FILE = re.compile(r"v(\d+)-(piece|select)-([0-9a-f]{16})-(\d{12})-(\d{6})\.npy")
_LAW_FIELDS: Final = frozenset({"law", "factor", "scale_adjustment"})
"""Fields of a market model that depend on its innovation law and not on its draws."""


class RunnerError(RuntimeError):
    """Raised when the runner cannot proceed: invalid inputs or plans, a piece or chunk
    that differs from the stored one, or arms that would not share their market paths."""


_FINANCIAL_STATUSES: Final = (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)


def default_workers() -> int:
    """Worker processes by default: every core but one, which the coordinator and the
    operating system keep."""
    return max(1, (os.cpu_count() or 2) - 1)


def status_of_exception(error: BaseException) -> PathStatus:
    """Status of a path whose run raised: invalid input for an input the engine cannot
    accept, optimiser error for a policy that cannot decide, computational error otherwise."""
    if isinstance(error, _INPUT_ERRORS):
        return PathStatus.INVALID_INPUT
    if isinstance(error, OptimiserError):
        return PathStatus.OPTIMISER_ERROR
    return PathStatus.COMPUTATIONAL_ERROR


def unavailable_row(
    path_id: int, status: PathStatus, *, default_weight: float = math.nan
) -> PathSummary:
    """Summary row of a path with a non-financial status and no path record: every
    financial column not applicable, every count not recorded.

    Raises:
        RunnerError: If the status is financial.
    """
    if status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE):
        raise RunnerError("an unavailable row has a non-financial status")
    nan = math.nan
    return PathSummary(
        path_id=int(path_id),
        status=STATUS_CODES[status],
        survival_days=-1,
        censored=0,
        failure_day=0,
        failure_position=0,
        failure_class=0,
        failure_counterparty=0,
        failure_amount=nan,
        unmet_amount=nan,
        numerical_unmet=0,
        nav_at_failure=nan,
        min_headroom=nan,
        min_headroom_day=0,
        nav_min=nan,
        nav_min_day=0,
        max_drawdown=nan,
        nav_horizon=nan,
        first_insolvent_day=0,
        funding_cost=nan,
        liquidation_cost=nan,
        credit_loss=nan,
        terminal_free_cash=nan,
        terminal_new_borrowing=nan,
        terminal_new_standby=nan,
        terminal_free_cash_net=nan,
        engine_rejections=NOT_RECORDED,
        policy_rejections=NOT_RECORDED,
        policy_clips=NOT_RECORDED,
        reconciliation_violations=NOT_RECORDED,
        beyond_range=-1,
        default_weight=float(default_weight),
        default_day_a=0,
        closeout_posted_a=nan,
        closeout_ia_a=nan,
        closeout_payable_a=nan,
        closeout_in_horizon_a=-1,
        default_day_b=0,
        closeout_posted_b=nan,
        closeout_ia_b=nan,
        closeout_payable_b=nan,
        closeout_in_horizon_b=-1,
    )


# Path faults -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PathFault:
    """Why paths have a non-financial status without a path record.

    Attributes:
        first_path_id: First path identifier concerned.
        last_path_id: Last path identifier concerned (the same for one path).
        status: Status given to the paths.
        error: Name of the exception type.
        message: Exception message, shortened.
    """

    first_path_id: int
    last_path_id: int
    status: str
    error: str
    message: str

    @classmethod
    def of(cls, first: int, last: int, error: BaseException) -> PathFault:
        """Fault of a range of paths from an exception."""
        return cls(
            int(first),
            int(last),
            str(status_of_exception(error)),
            type(error).__name__,
            _message(error),
        )

    @classmethod
    def of_record(cls, path_id: int, error: ErrorRecord) -> PathFault:
        """Fault of one path to which the engine itself gave a non-financial status, from
        the error the engine recorded."""
        return cls(
            int(path_id),
            int(path_id),
            str(error.status),
            error.error_type,
            _message(Exception(error.message)),
        )

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "first_path_id": self.first_path_id,
            "last_path_id": self.last_path_id,
            "status": self.status,
            "error": self.error,
            "message": self.message,
        }


def _message(error: BaseException) -> str:
    text = " ".join(str(error).split())
    for prefix, replacement in ((str(Path.cwd()), "."), (str(Path.home()), "~")):
        if len(prefix) > 1:
            text = text.replace(prefix, replacement)
    return text[:MESSAGE_LIMIT]


# Resolved inputs and the computation of a block ------------------------------------------


@dataclass(frozen=True, slots=True)
class PathInputs:
    """Everything a path of one cell or arm needs, resolved in the process that runs it.

    Attributes:
        configuration: Fund configuration, with any contract-term variant applied.
        parameters: Parameter file, with any market-model sensitivity applied.
        conditions: Funding conditions of the scenario, standby limit and renewal notice.
        policy: Builder of a fresh policy for one path.
        model: Market model of a stochastic cell; None for a deterministic scenario.
        scenario: Market states of a deterministic scenario; None for a stochastic cell.
        default: Dealer-default design; stochastic cells only.

    Raises:
        RunnerError: If neither or both of ``model`` and ``scenario`` are given, or a
            deterministic scenario carries defaults.
    """

    configuration: FundConfig
    parameters: ParameterFile
    conditions: FundingConditions
    policy: Callable[[], Policy]
    model: MarketModel | None = None
    scenario: tuple[MarketState, ...] | None = None
    default: DefaultDesign = NO_DEFAULT

    def __post_init__(self) -> None:
        if (self.model is None) == (self.scenario is None):
            raise RunnerError("inputs hold a market model or a scenario path, not both")
        if self.scenario is not None and self.default.mode is not DefaultMode.NONE:
            raise RunnerError("a deterministic scenario models no dealer default")

    @property
    def stochastic(self) -> bool:
        """True for simulated paths."""
        return self.model is not None


def _models_equal(first: MarketModel, second: MarketModel, skip: frozenset[str]) -> bool:
    for item in fields(first):
        if item.name in skip:
            continue
        a = getattr(first, item.name)
        b = getattr(second, item.name)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not np.array_equal(np.asarray(a), np.asarray(b)):
                return False
        elif a != b:
            return False
    return True


def same_market_model(first: MarketModel, second: MarketModel) -> bool:
    """True when two market models are equal field by field (arrays element by element),
    so that they draw identical paths from the same identifiers."""
    return _models_equal(first, second, frozenset())


def paired_market_models(first: MarketModel, second: MarketModel) -> bool:
    """True when two market models give paired paths from the same identifiers: equal
    models, or models that differ only in their innovation law, which share their normal
    draws path by path."""
    return _models_equal(first, second, _LAW_FIELDS)


def counterparty_model(inputs: PathInputs, root_seed: int = ROOT_SEED) -> CounterpartyModel:
    """Counterparty model of a cell with dealer defaults: every dealer at the design's
    intensity preset and ``beta``, the frozen scales of its calibration set, on the cell's
    market model.

    Raises:
        RunnerError: If the inputs carry no defaults or the counterparty model's market
            differs from the cell's.
    """
    design = inputs.default
    model = inputs.model
    if model is None or design.mode is DefaultMode.NONE:
        raise RunnerError("a counterparty model is built for stochastic cells with defaults")
    if design.preset is None or design.beta is None:
        raise RunnerError("a default design names its intensity preset and beta")
    built = CounterpartyModel.build(
        inputs.configuration,
        inputs.parameters,
        [DealerIntensity.of(dealer, design.preset, design.beta) for dealer in DEALERS],
        regime=model.regime,
        law=model.law,
        calibration_set=design.calibration_set,
        overnight_addon=model.overnight_addon,
        root_seed=root_seed,
    )
    if not same_market_model(built.market, model):
        raise RunnerError("the counterparty model's market differs from the cell's market model")
    return built


@dataclass(frozen=True, slots=True)
class BlockResult:
    """Summaries of the paths of one block.

    Attributes:
        rows: Summary rows in path order.
        faults: Paths given a non-financial status because their run raised.
    """

    rows: SummaryArray
    faults: tuple[PathFault, ...]


@dataclass(frozen=True, slots=True)
class _PathSetup:
    """Market states and defaults of one path."""

    path_id: int
    states: Callable[[], Sequence[MarketState]]
    beyond: npt.NDArray[np.bool_] | None
    schedule: DefaultSchedule | None
    weight: float


def _setups(
    inputs: PathInputs,
    block: PathBlock | None,
    root_seed: int,
    counterparty: CounterpartyModel | None,
) -> list[_PathSetup]:
    if inputs.scenario is not None:
        if block is not None:
            raise RunnerError("a deterministic scenario is one path without a block")
        scenario = inputs.scenario
        return [_PathSetup(DETERMINISTIC_PATH_ID, lambda: scenario, None, None, math.nan)]
    model = inputs.model
    if block is None or model is None:
        raise RunnerError("simulated paths need a block of identifiers")
    design = inputs.default
    ids = block.path_ids
    if design.mode is DefaultMode.NONE:
        market = simulate(model, block, root_seed=root_seed)
        beyond = market.beyond_range
        return [
            _PathSetup(
                int(ids[row]),
                partial(market_states, model, market, row),
                beyond[row],
                None,
                math.nan,
            )
            for row in range(block.count)
        ]
    chosen = counterparty if counterparty is not None else counterparty_model(inputs, root_seed)
    paths = chosen.simulate(block, exposures=False)
    beyond = paths.market.beyond_range
    setups: list[_PathSetup] = []
    if design.mode is DefaultMode.UNCONDITIONAL:
        for row in range(block.count):
            setups.append(
                _PathSetup(
                    int(ids[row]),
                    partial(paths.states, row),
                    beyond[row],
                    paths.schedule(row),
                    math.nan,
                )
            )
        return setups
    dealer = design.dealer
    if dealer is None:
        raise RunnerError("a paired default design names its dealer")
    sample = paths.conditional(dealer)
    others = paths.others(dealer) if design.keep_other_defaults else None
    days = np.asarray(sample.days)
    weights = np.asarray(sample.weights, dtype=np.float64)
    for row in range(block.count):
        forced = design.mode is DefaultMode.FORCED and int(days[row]) != NO_DEFAULT_DAY
        schedule = (
            sample.forced_schedule(row, others)
            if forced
            else sample.no_default_schedule(row, others)
        )
        setups.append(
            _PathSetup(
                int(ids[row]),
                partial(paths.states, row),
                beyond[row],
                schedule,
                float(weights[row]),
            )
        )
    return setups


def _run_one(inputs: PathInputs, setup: _PathSetup) -> tuple[PathSummary, ErrorRecord | None]:
    """Summary row of one path, with the error the engine recorded when it gave the path a
    non-financial status itself."""
    opened = open_institution(inputs.configuration, inputs.parameters)
    opening_nav = opened.state.nav()
    policy = inputs.policy()
    states = setup.states()
    if setup.schedule is None:
        record = run_standard(opened, states, inputs.conditions, policy, PATH_OPTIONS)
        row = summarise(
            record,
            path_id=setup.path_id,
            opening_nav=opening_nav,
            beyond_range=setup.beyond,
            policy=policy,
            default_weight=setup.weight,
        )
        return row, record.error
    design = inputs.default
    defaulted = run_with_defaults(
        opened,
        states,
        inputs.conditions,
        policy,
        setup.schedule,
        margin_period=design.margin_period,
        recovery_rate=design.recovery_rate,
        default_move=design.move,
        options=PATH_OPTIONS,
    )
    row = summarise(
        defaulted,
        path_id=setup.path_id,
        opening_nav=opening_nav,
        beyond_range=setup.beyond,
        policy=policy,
        default_weight=setup.weight,
    )
    return row, defaulted.record.error


def _block_ids(block: PathBlock | None) -> list[int]:
    if block is None:
        return [DETERMINISTIC_PATH_ID]
    return [int(v) for v in block.path_ids]


def failed_block(block: PathBlock | None, error: BaseException) -> BlockResult:
    """Summaries of a block none of whose paths could be run: every path gets the status of
    the error."""
    ids = _block_ids(block)
    status = status_of_exception(error)
    rows = summary_array([unavailable_row(pid, status) for pid in ids])
    return BlockResult(rows, (PathFault.of(ids[0], ids[-1], error),))


def run_block(
    inputs: PathInputs,
    block: PathBlock | None,
    *,
    root_seed: int = ROOT_SEED,
    counterparty: CounterpartyModel | None = None,
) -> BlockResult:
    """Run and summarise the paths of a block (None for a deterministic scenario).

    A path that raises gets a non-financial status and a fault, and so does a path to which
    the engine itself gives a non-financial status (its fault carries the error the engine
    recorded); if the block's market paths or defaults cannot be built, every path of the
    block does.

    Args:
        inputs: Resolved inputs of the cell or arm.
        block: Paths by purpose and local index; None for a deterministic scenario.
        root_seed: Root seed of the market and threshold streams.
        counterparty: Counterparty model of a cell with defaults, built for ``root_seed``;
            built here when None.
    """
    try:
        setups = _setups(inputs, block, root_seed, counterparty)
    except Exception as error:
        return failed_block(block, error)
    rows: list[PathSummary] = []
    faults: list[PathFault] = []
    for setup in setups:
        try:
            row, recorded = _run_one(inputs, setup)
        except Exception as error:
            rows.append(
                unavailable_row(
                    setup.path_id, status_of_exception(error), default_weight=setup.weight
                )
            )
            faults.append(PathFault.of(setup.path_id, setup.path_id, error))
            continue
        rows.append(row)
        if recorded is not None and recorded.status not in _FINANCIAL_STATUSES:
            faults.append(PathFault.of_record(setup.path_id, recorded))
    return BlockResult(summary_array(rows), tuple(faults))


def contiguous_blocks(path_ids: npt.ArrayLike, size: int = CHUNK_PATHS) -> list[PathBlock]:
    """Increasing path identifiers as blocks of consecutive paths of one purpose, each of
    at most ``size`` paths.

    Raises:
        RunnerError: If the identifiers are empty or not strictly increasing.
    """
    ids = _path_ids(path_ids)
    if size < 1:
        raise RunnerError("a block holds at least one path")
    blocks: list[PathBlock] = []
    run_start = 0
    for index in range(1, ids.shape[0] + 1):
        if (
            index < ids.shape[0]
            and ids[index] == ids[index - 1] + 1
            and purpose_of(int(ids[index]))[0] == purpose_of(int(ids[index - 1]))[0]
        ):
            continue
        purpose, local = purpose_of(int(ids[run_start]))
        count = index - run_start
        for offset in range(0, count, size):
            blocks.append(PathBlock(purpose, local + offset, min(size, count - offset)))
        run_start = index
    return blocks


def run_ids(
    inputs: PathInputs,
    path_ids: npt.ArrayLike,
    *,
    root_seed: int = ROOT_SEED,
    counterparty: CounterpartyModel | None = None,
) -> BlockResult:
    """Run and summarise the paths of an explicit, increasing list of identifiers, block by
    block of consecutive identifiers; rows in identifier order."""
    parts = [
        run_block(inputs, block, root_seed=root_seed, counterparty=counterparty)
        for block in contiguous_blocks(path_ids)
    ]
    return BlockResult(
        np.concatenate([part.rows for part in parts]),
        tuple(itertools.chain.from_iterable(part.faults for part in parts)),
    )


def status_counts(rows: SummaryArray) -> tuple[int, ...]:
    """Paths by status code, in the order of ``STATUS_CODES``."""
    codes = check_summary(rows)["status"]
    return tuple(int(np.count_nonzero(codes == code)) for code in STATUS_CODES.values())


# Specifications of the function boundary ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """A standard policy and its forecasting choices.

    Attributes:
        name: Standard policy name.
        uncommitted_forecast: Forecast of uncommitted funding after today.
        planning: Declared choices of the rolling-horizon policy.
    """

    name: str
    uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY
    planning: RollingHorizonSettings | None = None

    def build(self, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        """A fresh policy for one path."""
        return standard_policy(
            self.name,
            configuration,
            uncommitted_forecast=self.uncommitted_forecast,
            parameters=parameters,
            planning=self.planning,
        )


@dataclass(frozen=True, slots=True)
class Regimes:
    """Funding scenario, covariance regime and innovation law of a run.

    Attributes:
        funding: Funding regime or named lattice point.
        regime_set: The funding regimes.
        lattice: The funding lattice.
        covariance: Covariance regime.
        law: Innovation law.
        equity_premium: Equity risk premium, continuously compounded decimal a year.
    """

    funding: str
    regime_set: RegimeSet
    lattice: FundingLattice
    covariance: str = "full"
    law: DistributionName = PRIMARY_LAW
    equity_premium: float = 0.0


@dataclass(frozen=True, slots=True)
class Arm:
    """One arm of a paired run.

    Attributes:
        name: Name of the arm, distinct within a run.
        configuration: Fund configuration of the arm.
        policy: Policy of the arm.
        standby_limit: Standby facility limit, USD millions; the configured one when None.
        renewal_notice_days: Term-renewal notice; the configured one when None.
        default: Dealer-default design.
        law: Innovation law of the arm; the run's law when None.
    """

    name: str
    configuration: FundConfig
    policy: PolicySpec
    standby_limit: float | None = None
    renewal_notice_days: int | None = None
    default: DefaultDesign = NO_DEFAULT
    law: DistributionName | None = None


def arm_inputs(arm: Arm, parameters: ParameterFile, regimes: Regimes) -> PathInputs:
    """Resolved inputs of an arm."""
    conditions = scenario_conditions(
        arm.configuration,
        regimes.funding,
        regimes=regimes.regime_set,
        lattice=regimes.lattice,
        standby_limit=arm.standby_limit,
        renewal_notice_days=arm.renewal_notice_days,
    )
    model = configured_market_model(
        arm.configuration,
        parameters,
        regimes.covariance,
        regimes.law if arm.law is None else arm.law,
        equity_premium=regimes.equity_premium,
    )
    return PathInputs(
        configuration=arm.configuration,
        parameters=parameters,
        conditions=conditions,
        policy=partial(arm.policy.build, arm.configuration, parameters),
        model=model,
        default=arm.default,
    )


@dataclass(frozen=True, slots=True)
class PairedSpec:
    """Arms of a paired run with their shared parameters and regimes."""

    arms: tuple[Arm, ...]
    parameters: ParameterFile
    regimes: Regimes


def policy_class(policy: str) -> str:
    """Class of a policy for cost estimates: the rolling-horizon program or a rule."""
    return ROLLING_HORIZON if policy == ROLLING_HORIZON else "rule"


def cost_class(cell: Cell) -> str:
    """Cost class of a cell: its policy class, with ``SCENARIO_SUFFIX`` for a
    deterministic cell (one path, its inputs resolved for it alone)."""
    kind = policy_class(cell.policy)
    return kind if cell.stochastic else f"{kind}{SCENARIO_SUFFIX}"


@dataclass(frozen=True, slots=True)
class Throughput:
    """Measured throughput of a run.

    Attributes:
        workers: Worker processes (0 for a run in the calling process).
        path_runs: Paths run (one engine run of one path of one cell or arm).
        machine_seconds: Worker-seconds spent computing them.
        wall_seconds: Elapsed time of the run.
        class_path_runs: Path runs by policy class.
        class_machine_seconds: Worker-seconds by policy class.
    """

    workers: int
    path_runs: int
    machine_seconds: float
    wall_seconds: float
    class_path_runs: Mapping[str, int] = field(default_factory=dict)
    class_machine_seconds: Mapping[str, float] = field(default_factory=dict)

    @property
    def paths_per_second_per_worker(self) -> float:
        """Paths a worker completes in a second of its time; NaN before any."""
        return self.path_runs / self.machine_seconds if self.machine_seconds > 0.0 else math.nan

    @property
    def paths_per_second(self) -> float:
        """Paths completed per second of elapsed time; NaN before any time has elapsed."""
        return self.path_runs / self.wall_seconds if self.wall_seconds > 0.0 else math.nan

    @property
    def occupancy(self) -> float:
        """Worker-seconds of computation per second of elapsed time; NaN before any time
        has elapsed."""
        return self.machine_seconds / self.wall_seconds if self.wall_seconds > 0.0 else math.nan

    def seconds_per_path(self) -> dict[str, float]:
        """Measured worker-seconds a path, by policy class."""
        return {
            kind: self.class_machine_seconds.get(kind, 0.0) / runs
            for kind, runs in self.class_path_runs.items()
            if runs > 0 and self.class_machine_seconds.get(kind, 0.0) > 0.0
        }

    def speed_up(self, serial: Mapping[str, float] = PRIOR_SECONDS_PER_PATH) -> float:
        """Parallel speed-up: the single-process seconds of the paths run, at the cost
        per path of ``serial`` by policy class, per second of elapsed time; NaN before any
        time has elapsed or without class counts."""
        if self.wall_seconds <= 0.0 or not self.class_path_runs:
            return math.nan
        work = math.fsum(
            runs * serial.get(kind, PRIOR_SECONDS_PER_PATH["rule"])
            for kind, runs in self.class_path_runs.items()
        )
        return work / self.wall_seconds

    def as_record(self, serial: Mapping[str, float] = PRIOR_SECONDS_PER_PATH) -> dict[str, object]:
        """Plain-data form, NaN written as None."""

        def finite(value: float) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "workers": self.workers,
            "path_runs": self.path_runs,
            "machine_seconds": self.machine_seconds,
            "wall_seconds": self.wall_seconds,
            "paths_per_second": finite(self.paths_per_second),
            "paths_per_second_per_worker": finite(self.paths_per_second_per_worker),
            "occupancy": finite(self.occupancy),
            "speed_up": finite(self.speed_up(serial)),
            "serial_seconds_per_path": dict(serial),
            "class_path_runs": dict(self.class_path_runs),
            "class_machine_seconds": dict(self.class_machine_seconds),
            "seconds_per_path": self.seconds_per_path(),
        }


@dataclass(frozen=True, slots=True)
class RunResult:
    """Summaries of a run of one arm.

    Attributes:
        path_ids: Path identifiers, increasing.
        summaries: One summary row per path, in identifier order.
        faults: Paths given a non-financial status because their run raised.
        throughput: Measured throughput.
    """

    path_ids: IntArray
    summaries: SummaryArray
    faults: tuple[PathFault, ...]
    throughput: Throughput

    def statuses(self) -> dict[str, int]:
        """Paths by status."""
        return dict(zip(_STATUS_NAMES, status_counts(self.summaries), strict=True))


@dataclass(frozen=True, slots=True)
class PairedRunResult:
    """Summaries of several arms on the same paths.

    Attributes:
        path_ids: Path identifiers, increasing.
        summaries: Summary rows of each arm, in identifier order.
        faults: Faults of each arm.
        throughput: Measured throughput (one path run per arm and path).
    """

    path_ids: IntArray
    summaries: Mapping[str, SummaryArray]
    faults: Mapping[str, tuple[PathFault, ...]]
    throughput: Throughput

    def arm(self, name: str) -> RunResult:
        """The result of one arm."""
        return RunResult(self.path_ids, self.summaries[name], self.faults[name], self.throughput)


# Worker processes ----------------------------------------------------------------------------


class _WorkerContext:
    """What a worker process keeps between jobs: the store, the cell resolver or the arms
    of a paired run, and a bounded cache of resolved inputs and counterparty models."""

    def __init__(
        self,
        store: StudyStore | None,
        resolver_factory: Callable[[], CellResolver] | None,
        paired: PairedSpec | None,
    ) -> None:
        self.store = store
        self.resolver = None if resolver_factory is None else resolver_factory()
        self.paired = paired
        self._inputs: OrderedDict[str, PathInputs | Exception] = OrderedDict()
        self._counterparty: OrderedDict[tuple[str, int], CounterpartyModel | Exception] = (
            OrderedDict()
        )

    def inputs(self, key: str, build: Callable[[], PathInputs]) -> PathInputs | Exception:
        """Resolved inputs of a key, or the error that resolving them raised."""
        if key in self._inputs:
            self._inputs.move_to_end(key)
            return self._inputs[key]
        try:
            value: PathInputs | Exception = build()
        except Exception as error:
            value = error
        self._inputs[key] = value
        while len(self._inputs) > WORKER_CACHE_SIZE:
            self._inputs.popitem(last=False)
        return value

    def counterparty(
        self, key: str, inputs: PathInputs, root_seed: int
    ) -> CounterpartyModel | Exception | None:
        """Counterparty model of inputs with defaults at a root seed; None without
        defaults."""
        if inputs.default.mode is DefaultMode.NONE or inputs.model is None:
            return None
        cache_key = (key, root_seed)
        if cache_key in self._counterparty:
            self._counterparty.move_to_end(cache_key)
            return self._counterparty[cache_key]
        try:
            value: CounterpartyModel | Exception = counterparty_model(inputs, root_seed)
        except Exception as error:
            value = error
        self._counterparty[cache_key] = value
        while len(self._counterparty) > WORKER_CACHE_SIZE:
            self._counterparty.popitem(last=False)
        return value

    def run(
        self, key: str, build: Callable[[], PathInputs], block: PathBlock | None, root_seed: int
    ) -> BlockResult:
        """Run a block of the inputs of a key."""
        inputs = self.inputs(key, build)
        if isinstance(inputs, Exception):
            return failed_block(block, inputs)
        model = self.counterparty(key, inputs, root_seed)
        if isinstance(model, Exception):
            return failed_block(block, model)
        return run_block(inputs, block, root_seed=root_seed, counterparty=model)

    def run_ids(
        self, key: str, build: Callable[[], PathInputs], ids: IntArray, root_seed: int
    ) -> BlockResult:
        """Run explicit identifiers of the inputs of a key, block by block."""
        parts = [self.run(key, build, block, root_seed) for block in contiguous_blocks(ids)]
        return BlockResult(
            np.concatenate([part.rows for part in parts]),
            tuple(itertools.chain.from_iterable(part.faults for part in parts)),
        )


_CONTEXT: _WorkerContext | None = None
"""Context of a worker process, set once by its initialiser; never set in the coordinator."""


def _initialise_worker(
    store: StudyStore | None,
    resolver_factory: Callable[[], CellResolver] | None,
    paired: PairedSpec | None,
) -> None:
    global _CONTEXT
    _CONTEXT = _WorkerContext(store, resolver_factory, paired)


def _context() -> _WorkerContext:
    if _CONTEXT is None:
        raise RunnerError("the worker process was not initialised")
    return _CONTEXT


def _spawn_pool(
    workers: int,
    store: StudyStore | None,
    resolver_factory: Callable[[], CellResolver] | None,
    paired: PairedSpec | None,
) -> cf.ProcessPoolExecutor:
    return cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialise_worker,
        initargs=(store, resolver_factory, paired),
    )


def _stop_pool(pool: cf.ProcessPoolExecutor) -> None:
    """Shut a pool down without waiting for running jobs: queued jobs are cancelled and
    the worker processes are terminated (the executor has no public way to stop a running
    job). A terminated job writes nothing, since every file is written atomically."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5.0)


# The function boundary: run_many and run_paired ------------------------------------------


@dataclass(frozen=True, slots=True)
class _ArmsOutcome:
    results: tuple[BlockResult, ...]
    seconds: tuple[float, ...]


def _arms_block(context: _WorkerContext, block: PathBlock, root_seed: int) -> _ArmsOutcome:
    spec = context.paired
    if spec is None:
        raise RunnerError("the worker holds no paired run")
    results: list[BlockResult] = []
    seconds: list[float] = []
    reference: MarketModel | None = None
    for arm in spec.arms:
        started = time.perf_counter()
        key = f"arm:{arm.name}"
        build = partial(arm_inputs, arm, spec.parameters, spec.regimes)
        inputs = context.inputs(key, build)
        if not isinstance(inputs, Exception) and inputs.model is not None:
            if reference is None:
                reference = inputs.model
            elif not paired_market_models(reference, inputs.model):
                raise RunnerError(f"arm {arm.name} would not share the market paths of the first")
        results.append(context.run(key, build, block, root_seed))
        seconds.append(time.perf_counter() - started)
    return _ArmsOutcome(tuple(results), tuple(seconds))


def _arms_job(block: PathBlock, root_seed: int) -> _ArmsOutcome:
    return _arms_block(_context(), block, root_seed)


def _path_ids(path_ids: npt.ArrayLike) -> IntArray:
    ids = np.asarray(path_ids, dtype=np.int64)
    if ids.ndim != 1 or ids.shape[0] < 1:
        raise RunnerError("a run needs at least one path identifier")
    if np.any(np.diff(ids) <= 0):
        raise RunnerError("path identifiers are strictly increasing")
    for value in (int(ids[0]), int(ids[-1])):
        purpose_of(value)
    return ids


def run_paired(
    arms: Sequence[Arm],
    parameters: ParameterFile,
    regimes: Regimes,
    path_ids: npt.ArrayLike,
    root_seed: int = ROOT_SEED,
    *,
    workers: int | None = None,
    block_size: int | None = None,
    submission_seed: int | None = None,
) -> PairedRunResult:
    """Run several arms on identical market paths and default thresholds, in parallel by
    blocks of paths.

    Args:
        arms: The arms, with distinct names; their market models must be equal, or differ
            only in the innovation law.
        parameters: Parameter file.
        regimes: Funding scenario, covariance regime and law.
        path_ids: Global path identifiers, strictly increasing; an explicit list need not
            be consecutive.
        root_seed: Root seed of the streams.
        workers: Worker processes; 0 runs in the calling process. Every core but one when
            None.
        block_size: Paths per job; chosen from the path count and workers when None.
        submission_seed: Shuffles the order in which blocks are submitted; results never
            depend on it.

    Returns:
        Each arm's summaries in identifier order.

    Raises:
        RunnerError: If the arms or identifiers are invalid, or the arms' market models
            would not share their draws.
    """
    if not arms or len({arm.name for arm in arms}) != len(arms):
        raise RunnerError("a paired run has at least one arm and distinct names")
    ids = _path_ids(path_ids)
    count = default_workers() if workers is None else int(workers)
    if count < 0:
        raise RunnerError("the worker count is non-negative")
    size = block_size or max(1, min(CHUNK_PATHS, math.ceil(ids.shape[0] / max(1, 4 * count))))
    blocks = contiguous_blocks(ids, size)
    order = list(range(len(blocks)))
    if submission_seed is not None:
        random.Random(submission_seed).shuffle(order)
    spec = PairedSpec(tuple(arms), parameters, regimes)
    started = time.perf_counter()
    outcomes: dict[int, _ArmsOutcome] = {}
    if count == 0:
        context = _WorkerContext(None, None, spec)
        for index in order:
            outcomes[index] = _arms_block(context, blocks[index], root_seed)
    else:
        pool = _spawn_pool(count, None, None, spec)
        try:
            futures = {pool.submit(_arms_job, blocks[i], root_seed): i for i in order}
            for future in cf.as_completed(futures):
                outcomes[futures[future]] = future.result()
        except BaseException:
            _stop_pool(pool)
            raise
        pool.shutdown(wait=True)
    wall = time.perf_counter() - started
    summaries: dict[str, SummaryArray] = {}
    faults: dict[str, tuple[PathFault, ...]] = {}
    class_runs: dict[str, int] = {}
    class_seconds: dict[str, float] = {}
    for position, arm in enumerate(arms):
        parts = [outcomes[i].results[position] for i in range(len(blocks))]
        summaries[arm.name] = np.concatenate([part.rows for part in parts])
        faults[arm.name] = tuple(itertools.chain.from_iterable(part.faults for part in parts))
        kind = policy_class(arm.policy.name)
        class_runs[kind] = class_runs.get(kind, 0) + int(ids.shape[0])
        class_seconds[kind] = class_seconds.get(kind, 0.0) + math.fsum(
            outcomes[i].seconds[position] for i in range(len(blocks))
        )
    for rows in summaries.values():
        if not np.array_equal(rows["path_id"], ids):
            raise RunnerError("the summaries do not hold the requested paths in order")
    throughput = Throughput(
        workers=count,
        path_runs=int(ids.shape[0]) * len(arms),
        machine_seconds=math.fsum(class_seconds.values()),
        wall_seconds=wall,
        class_path_runs=class_runs,
        class_machine_seconds=class_seconds,
    )
    return PairedRunResult(ids, summaries, faults, throughput)


def run_many(
    configuration: FundConfig,
    parameters: ParameterFile,
    policy: PolicySpec | str,
    regimes: Regimes,
    path_ids: npt.ArrayLike,
    root_seed: int = ROOT_SEED,
    *,
    standby_limit: float | None = None,
    renewal_notice_days: int | None = None,
    default: DefaultDesign = NO_DEFAULT,
    workers: int | None = None,
    block_size: int | None = None,
    submission_seed: int | None = None,
) -> RunResult:
    """Run one configuration and policy under a set of regimes on given paths, in parallel
    by blocks of paths, and return the summaries in identifier order.

    The result does not depend on the number of workers, the block size or the order in
    which blocks complete. See ``run_paired`` for the arguments.
    """
    spec = policy if isinstance(policy, PolicySpec) else PolicySpec(policy)
    arm = Arm(spec.name, configuration, spec, standby_limit, renewal_notice_days, default)
    result = run_paired(
        (arm,),
        parameters,
        regimes,
        path_ids,
        root_seed,
        workers=workers,
        block_size=block_size,
        submission_seed=submission_seed,
    )
    return result.arm(arm.name)


def with_design_weights(no_default: SummaryArray, forced: SummaryArray) -> SummaryArray:
    """Rows of a no-default arm carrying the conditional weights ``F_n`` of the forced
    default arm run on the same identifiers, so that both arms are weighted alike.

    Raises:
        RunnerError: If the arms hold different paths or a forced row has no weight.
    """
    base = check_summary(no_default)
    other = check_summary(forced)
    if base.shape != other.shape or not np.array_equal(base["path_id"], other["path_id"]):
        raise RunnerError("the default arms hold different paths")
    weights = np.asarray(other["default_weight"], dtype=np.float64)
    if not np.all(np.isfinite(weights)):
        raise RunnerError("every path of the forced arm carries its weight")
    weighted = base.copy()
    weighted["default_weight"] = weights
    return weighted


def check_default_pairing(no_default: Cell, forced: Cell) -> None:
    """Check that a forced-default cell is the default arm of a no-default cell: the two
    differ in their default design only, the first has none and the second is forced.

    Raises:
        RunnerError: If they are not such a pair.
    """
    if differing_fields(no_default, forced) != frozenset({"default"}):
        raise RunnerError("the default arms differ in more than their default design")
    if no_default.default.mode is not DefaultMode.NONE:
        raise RunnerError("the no-default arm carries no default design")
    if forced.default.mode is not DefaultMode.FORCED:
        raise RunnerError("the default arm forces a default")


# Plans of the study --------------------------------------------------------------------------


class DeferredPlan(Protocol):
    """A plan resolved when the plans it needs are complete, such as a targeted paired
    sample drawn from the stored summaries of a reference cell."""

    @property
    def name(self) -> str:
        """Name of the plan within its cell."""
        ...

    @property
    def requires(self) -> tuple[tuple[Cell, str], ...]:
        """Cells and plan names that must be complete before the plan is resolved."""
        ...

    @property
    def expected_paths(self) -> int:
        """Paths the plan is expected to hold, for projections before it is resolved."""
        ...

    def resolve(self, store: StudyStore) -> PathPlan:
        """The plan, from stored results; equal results always give an equal plan."""
        ...


PlanSpec = PathPlan | DeferredPlan
"""A plan of a cell, given or deferred."""


def plan_state_name(name: str) -> str:
    """State name of a stored plan."""
    return f"{PLAN_STATE_PREFIX}{name}"


def stored_plan(store: StudyStore, cell: Cell, name: str) -> PathPlan | None:
    """A cell's stored plan; None when absent.

    Raises:
        RunnerError: If the stored plan cannot be read.
    """
    payload = store.read_state(cell, plan_state_name(name))
    if payload is None:
        return None
    try:
        return PathPlan.from_state(payload)
    except SamplingError as exc:
        raise RunnerError(f"{cell.short_hash}: {exc}") from None


def plan_chunks(plan: PathPlan) -> tuple[ChunkSpan, ...]:
    """Chunks of a plan's positions; none for an empty plan."""
    return chunk_spans(plan.path_count) if plan.path_count else ()


def plan_file(
    store: StudyStore, cell: Cell, kind: str, plan: PathPlan, start: int, count: int
) -> Path:
    """File of a piece (``piece``) or of a selection chunk (``select``) of a plan:
    positions ``[start, start + count)`` of the plan."""
    if kind not in ("piece", "select"):
        raise RunnerError(f"unknown plan file kind {kind!r}")
    if start < 0 or count < 1 or start + count > plan.path_count:
        raise RunnerError(f"positions {start}..{start + count - 1} leave plan {plan.name}")
    return store.cell_directory(cell) / (
        f"v{SUMMARY_SCHEMA_VERSION}-{kind}-{plan.short_digest}-{start:012d}-{count:06d}.npy"
    )


def _write_rows(path: Path, rows: SummaryArray, expected: IntArray) -> None:
    array = check_summary(rows)
    if not np.array_equal(array["path_id"], expected):
        raise RunnerError(f"{path.name}: the rows are not the plan's paths in order")
    data = npy_bytes(array)
    if path.exists():
        if path.read_bytes() != data:
            raise RunnerError(f"{path.name} exists with different content")
        return
    atomic_write_bytes(path, data)


def _read_rows(path: Path, expected: IntArray) -> SummaryArray:
    if not path.is_file():
        raise RunnerError(f"missing file {path.name}")
    try:
        array = check_summary(np.load(io.BytesIO(path.read_bytes()), allow_pickle=False))
    except (OSError, ValueError, SummaryError) as exc:
        raise RunnerError(f"cannot read {path.name}: {exc}") from None
    if not np.array_equal(array["path_id"], expected):
        raise RunnerError(f"{path.name} does not hold the plan's paths")
    return array


def write_piece(
    store: StudyStore, cell: Cell, plan: PathPlan, start: int, rows: SummaryArray
) -> Path:
    """Store the rows of a piece of a plan, positions ``[start, start + len(rows))``."""
    count = int(check_summary(rows).shape[0])
    path = plan_file(store, cell, "piece", plan, start, count)
    _write_rows(path, rows, plan.path_ids[start : start + count])
    return path


def read_plan_rows(store: StudyStore, cell: Cell, plan: PathPlan) -> SummaryArray:
    """Stored summary rows of every path of a plan, in identifier order.

    Raises:
        RunnerError: If a chunk is missing or does not hold the plan's paths.
    """
    if plan.path_count == 0:
        return empty_summary()
    if plan.contiguous:
        try:
            return store.read_paths(cell, PathRole.FINAL, 0, plan.path_count)
        except StorageError as exc:
            raise RunnerError(f"{cell.short_hash}: {exc}") from None
    ids = plan.path_ids
    parts = [
        _read_rows(
            plan_file(store, cell, "select", plan, span.start, span.count),
            ids[span.start : span.stop],
        )
        for span in plan_chunks(plan)
    ]
    rows: SummaryArray = np.concatenate(parts)
    return rows


def plan_complete(store: StudyStore, cell: Cell, plan: PathPlan) -> bool:
    """True when every chunk of a plan is stored."""
    for span in plan_chunks(plan):
        if plan.contiguous:
            if not store.has_chunk(cell, PathRole.FINAL, 0, span):
                return False
        elif not plan_file(store, cell, "select", plan, span.start, span.count).is_file():
            return False
    return True


def read_cell_rows(
    store: StudyStore, cell: Cell, plans: str | Sequence[str] = PRINCIPAL_PLAN
) -> SummaryArray:
    """Stored summary rows of a cell: its single path for a deterministic cell, otherwise
    the paths of the named plans together, in identifier order.

    Raises:
        RunnerError: If a plan is not stored or two plans hold the same path.
    """
    if not cell.stochastic:
        try:
            return store.read_paths(cell, PathRole.FINAL, 0, 1)
        except StorageError as exc:
            raise RunnerError(f"{cell.short_hash}: {exc}") from None
    names = (plans,) if isinstance(plans, str) else tuple(plans)
    parts: list[SummaryArray] = []
    for name in names:
        plan = stored_plan(store, cell, name)
        if plan is None:
            raise RunnerError(f"plan {name} of {cell.short_hash} is not stored")
        parts.append(read_plan_rows(store, cell, plan))
    if not parts:
        return empty_summary()
    rows: SummaryArray = np.concatenate(parts)
    order = np.argsort(rows["path_id"], kind="stable")
    rows = rows[order]
    if np.any(np.diff(rows["path_id"]) == 0):
        raise RunnerError(f"plans of {cell.short_hash} hold the same path twice")
    return rows


# Work of the study ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PieceJob:
    """One piece of work: positions ``[start, start + count)`` of a plan of a cell, or the
    single path of a deterministic cell.

    Attributes:
        cell_key: Key of the cell.
        plan: The plan; None for a deterministic cell.
        chunk_start: First position of the chunk the piece belongs to.
        start: First position of the piece within the plan.
        count: Paths of the piece.
    """

    cell_key: str
    plan: PathPlan | None
    chunk_start: int
    start: int
    count: int

    @property
    def name(self) -> str:
        """Name of the piece within its cell, as in the cell's timing state."""
        if self.plan is None:
            return DETERMINISTIC_PIECE
        return f"{self.plan.name}:{self.start}-{self.count}"

    @property
    def path_ids(self) -> IntArray:
        """Global identifiers of the piece's paths."""
        if self.plan is None:
            return np.array([DETERMINISTIC_PATH_ID], dtype=np.int64)
        return self.plan.path_ids[self.start : self.start + self.count]


@dataclass(frozen=True, slots=True)
class PieceOutcome:
    """What a worker reports for a piece it computed and stored.

    Attributes:
        job: The piece.
        machine_seconds: Worker-seconds spent, setup included.
        statuses: Paths by status code.
        events: Liquidity failures.
        numerical_events: Of those, failures of numerical scale.
        faults: Paths given a non-financial status because their run raised.
        isolated: Whether the piece ran alone after a worker process ended abnormally.
    """

    job: PieceJob
    machine_seconds: float
    statuses: tuple[int, ...]
    events: int
    numerical_events: int
    faults: tuple[PathFault, ...]
    isolated: bool = False


def resolve_cell(resolver: CellResolver, cell: Cell) -> PathInputs:
    """Resolved inputs of a cell through a resolver."""
    configuration = resolver.configuration(cell)
    parameters = resolver.parameters(cell)
    conditions = resolver.conditions(cell, configuration)
    policy = partial(resolver.policy, cell, configuration, parameters)
    if cell.stochastic:
        return PathInputs(
            configuration=configuration,
            parameters=parameters,
            conditions=conditions,
            policy=policy,
            model=resolver.market_model(cell, configuration, parameters),
            default=cell.default,
        )
    return PathInputs(
        configuration=configuration,
        parameters=parameters,
        conditions=conditions,
        policy=policy,
        scenario=tuple(resolver.scenario_path(cell, configuration, parameters)),
    )


def _outcome(job: PieceJob, result: BlockResult, seconds: float) -> PieceOutcome:
    rows = result.rows
    statuses = status_counts(rows)
    return PieceOutcome(
        job=job,
        machine_seconds=seconds,
        statuses=statuses,
        events=statuses[STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]],
        numerical_events=int(np.count_nonzero(numerical_failure_mask(rows))),
        faults=result.faults,
    )


def _store_piece(store: StudyStore, cell: Cell, job: PieceJob, rows: SummaryArray) -> None:
    if job.plan is None:
        store.write_chunk(cell, PathRole.FINAL, 0, ChunkSpan(0, 1), rows)
    else:
        write_piece(store, cell, job.plan, job.start, rows)


def _piece(context: _WorkerContext, job: PieceJob) -> PieceOutcome:
    started = time.perf_counter()
    store = context.store
    resolver = context.resolver
    if store is None or resolver is None:
        raise RunnerError("the worker holds no store or resolver")
    cell = Cell.from_key(job.cell_key)
    build = partial(resolve_cell, resolver, cell)
    if job.plan is None:
        if cell.stochastic:
            raise RunnerError("a stochastic cell runs the pieces of its plans")
        result = context.run(cell.key, build, None, ROOT_SEED)
    else:
        if not cell.stochastic:
            raise RunnerError("a deterministic cell has its single path only")
        result = context.run_ids(cell.key, build, job.path_ids, ROOT_SEED)
    _store_piece(store, cell, job, result.rows)
    return _outcome(job, result, time.perf_counter() - started)


def _piece_job(job: PieceJob) -> PieceOutcome:
    return _piece(_context(), job)


# Session settings and results ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Budget:
    """Budget of the cells of a group, in machine seconds (worker-seconds).

    Attributes:
        cell_machine_seconds: Budget of each cell of the group; None for no limit.
        group_machine_seconds: Budget of the group's cells together; None for no limit.
    """

    cell_machine_seconds: float | None = None
    group_machine_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("cell_machine_seconds", "group_machine_seconds"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise RunnerError(f"{name} is a finite non-negative number of seconds")


@dataclass(frozen=True, slots=True)
class Guard:
    """Computing guard of a session: after ``measure_seconds`` of elapsed time the session
    projects its total wall time from the throughput it measured at its working number of
    workers; if the projection exceeds ``limit_seconds`` it stops submitting work and the
    measured rates are reported.

    Raises:
        RunnerError: If a time is not finite and positive.
    """

    measure_seconds: float = GUARD_MEASURE_SECONDS
    limit_seconds: float = GUARD_LIMIT_SECONDS

    def __post_init__(self) -> None:
        for name in ("measure_seconds", "limit_seconds"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise RunnerError(f"{name} is a positive number of seconds")


@dataclass(frozen=True, slots=True)
class Projection:
    """Remaining machine and wall time of pending work.

    Attributes:
        workers: Worker processes.
        path_runs: Path runs still to do, by policy class.
        seconds_per_path: Worker-seconds a path used, by policy class.
        measured: Policy classes whose cost was measured in the run; the others use the
            prior cost.
        machine_seconds: Worker-seconds still needed.
        occupancy: Worker-seconds per second of elapsed time used to convert them.
        wall_seconds: Wall seconds still needed: machine seconds over the occupancy.
    """

    workers: int
    path_runs: Mapping[str, int]
    seconds_per_path: Mapping[str, float]
    measured: tuple[str, ...]
    machine_seconds: float
    occupancy: float
    wall_seconds: float

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "workers": self.workers,
            "path_runs": dict(self.path_runs),
            "seconds_per_path": dict(self.seconds_per_path),
            "measured": list(self.measured),
            "machine_seconds": self.machine_seconds,
            "occupancy": self.occupancy,
            "wall_seconds": self.wall_seconds,
        }


def project(
    path_runs: Mapping[str, int],
    seconds_per_path: Mapping[str, float],
    occupancy: float,
    workers: int,
    *,
    measured: Sequence[str] = (),
    extra_machine_seconds: float = 0.0,
) -> Projection:
    """Projection of pending path runs at given costs per path and occupancy.

    Args:
        path_runs: Path runs still to do, by policy class.
        seconds_per_path: Worker-seconds a path, by policy class; the prior cost of a class
            not given.
        occupancy: Worker-seconds per second of elapsed time.
        workers: Worker processes.
        measured: Classes whose cost was measured.
        extra_machine_seconds: Worker-seconds of other pending work.

    Raises:
        RunnerError: If the occupancy is not positive or a count is negative.
    """
    if not (math.isfinite(occupancy) and occupancy > 0.0):
        raise RunnerError("the occupancy is a positive number")
    if any(v < 0 for v in path_runs.values()) or extra_machine_seconds < 0.0:
        raise RunnerError("pending work is non-negative")
    costs = {
        kind: float(seconds_per_path.get(kind, PRIOR_SECONDS_PER_PATH.get(kind, 0.065)))
        for kind in sorted(set(path_runs) | set(PRIOR_SECONDS_PER_PATH))
    }
    machine = (
        math.fsum(runs * costs[kind] for kind, runs in path_runs.items()) + extra_machine_seconds
    )
    return Projection(
        workers=int(workers),
        path_runs={kind: int(v) for kind, v in sorted(path_runs.items())},
        seconds_per_path=costs,
        measured=tuple(sorted(measured)),
        machine_seconds=machine,
        occupancy=occupancy,
        wall_seconds=machine / occupancy,
    )


@dataclass(frozen=True, slots=True)
class GuardOutcome:
    """What the guard measured and decided.

    Attributes:
        elapsed_seconds: Elapsed time of the session when it measured.
        projection: Projection of the remaining work.
        projected_total_seconds: Elapsed plus remaining wall time.
        limit_seconds: The limit.
        stopped: Whether the session stopped because the projection exceeds the limit.
        throughput: Throughput measured until then.
    """

    elapsed_seconds: float
    projection: Projection
    projected_total_seconds: float
    limit_seconds: float
    stopped: bool
    throughput: Throughput

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "elapsed_seconds": self.elapsed_seconds,
            "projection": self.projection.as_record(),
            "projected_total_seconds": self.projected_total_seconds,
            "limit_seconds": self.limit_seconds,
            "stopped": self.stopped,
            "throughput": self.throughput.as_record(),
        }


@dataclass(frozen=True, slots=True)
class ManifestInputs:
    """Inputs of the run manifest the runner writes.

    Attributes:
        configuration_hash: Content hash of the configurations of the run.
        parameter_hash: Content hash of the parameter file.
        protocol_checksum: SHA-256 checksum of the study design document in force.
        solver_options: Options of every optimiser solve.
        inputs: Content hashes of other inputs by name.
        seeds: Root seeds by name; the principal root seed when None.
        code_version: Code digest of the run, fixed when the run starts; the digest of the
            installed source when the manifest is written when None.
    """

    configuration_hash: str
    parameter_hash: str
    protocol_checksum: str
    solver_options: Mapping[str, object] = field(default_factory=dict)
    inputs: Mapping[str, str] = field(default_factory=dict)
    seeds: Mapping[str, int] | None = None
    code_version: str | None = None


class CellStatus(StrEnum):
    """Status of a cell in the study."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    NOT_COMPUTED = "not_computed"


@dataclass(frozen=True, slots=True)
class CellOutcome:
    """Result of the runner for one cell.

    Attributes:
        cell: The cell.
        status: Its status.
        reason: Why it is not computed or not finished; empty when done.
        path_count: Paths of its resolved plans; 1 for a deterministic cell.
        plans: Names of its resolved plans.
        machine_seconds: Worker-seconds spent on the cell, every session.
    """

    cell: Cell
    status: CellStatus
    reason: str
    path_count: int
    plans: tuple[str, ...]
    machine_seconds: float


@dataclass(frozen=True, slots=True)
class StudyOutcome:
    """Result of a session of the study runner.

    Attributes:
        cells: Outcome of every cell, by key.
        throughput: Measured throughput of the session.
        progress: The last progress written.
        manifest: The run manifest written; None without manifest inputs.
        interrupted: Whether the session stopped before every cell finished.
        guard: What the guard measured; None without a guard or before it measured.
    """

    cells: Mapping[str, CellOutcome]
    throughput: Throughput
    progress: Progress
    manifest: RunManifest | None
    interrupted: bool
    guard: GuardOutcome | None = None


# Coordinator bookkeeping ---------------------------------------------------------------------


@dataclass
class _PlanTrack:
    """The coordinator's view of one resolved plan of a cell."""

    plan: PathPlan
    chunks: tuple[ChunkSpan, ...]
    done: set[int] = field(default_factory=set)
    pieces: dict[int, int] = field(default_factory=dict)
    in_flight: set[int] = field(default_factory=set)

    @property
    def complete(self) -> bool:
        return len(self.done) == len(self.chunks)


@dataclass
class _Track:
    """The coordinator's view of one cell."""

    cell: Cell
    index: int
    group_index: int
    home: str
    budget: float | None
    specs: tuple[PlanSpec, ...]
    plans: dict[str, _PlanTrack] = field(default_factory=dict)
    single_done: bool = False
    single_in_flight: bool = False
    contrasts: list[str] = field(default_factory=list)
    dependents: set[str] = field(default_factory=set)
    timing: dict[str, dict[str, object]] = field(default_factory=dict)
    faults: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    running: set[str] = field(default_factory=set)
    status: CellStatus = CellStatus.PENDING
    reason: str = ""

    @property
    def finished(self) -> bool:
        return self.status in (CellStatus.DONE, CellStatus.NOT_COMPUTED)

    @property
    def kind(self) -> str:
        return cost_class(self.cell)

    def spent(self) -> float:
        return math.fsum(_number(t.get("machine_seconds")) for t in self.timing.values())

    def path_runs(self) -> int:
        return sum(int(_number(t.get("path_runs"))) for t in self.timing.values())

    def resolved(self) -> bool:
        return all(spec.name in self.plans for spec in self.specs)

    def path_count(self) -> int:
        if not self.cell.stochastic:
            return 1
        return sum(p.plan.path_count for p in self.plans.values())


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _specs(value: PlanSpec | Sequence[PlanSpec]) -> tuple[PlanSpec, ...]:
    if isinstance(value, PathPlan) or not isinstance(value, Sequence):
        return (value,)
    return tuple(value)


class StudyRunner:
    """Coordinator of the study's cells over a pool of worker processes.

    Args:
        store: Storage of the study.
        resolver_factory: Picklable callable that builds the cell resolver; called once in
            every worker process (and once in the calling process when ``workers`` is 0).
        workers: Worker processes; 0 runs every piece in the calling process. Every core
            but one when None.
        piece_paths: Paths of a piece of work; divides ``CHUNK_PATHS``.
        serial_seconds_per_path: Single-process cost of a path by policy class, for the
            parallel speed-up.
        progress_interval: Longest interval between two writes of the progress file,
            seconds.
        max_in_flight: Pieces submitted ahead of completion; two more than the workers
            when None.
    """

    def __init__(
        self,
        store: StudyStore,
        resolver_factory: Callable[[], CellResolver],
        *,
        workers: int | None = None,
        piece_paths: int = PIECE_PATHS,
        serial_seconds_per_path: Mapping[str, float] = PRIOR_SECONDS_PER_PATH,
        progress_interval: float = PROGRESS_INTERVAL_SECONDS,
        max_in_flight: int | None = None,
    ) -> None:
        self.store = store
        self.resolver_factory = resolver_factory
        self.workers = default_workers() if workers is None else int(workers)
        if self.workers < 0:
            raise RunnerError("the worker count is non-negative")
        if isinstance(piece_paths, bool) or piece_paths < 1 or CHUNK_PATHS % piece_paths:
            raise RunnerError(f"a piece holds a divisor of {CHUNK_PATHS} paths")
        self.piece_paths = int(piece_paths)
        self.serial_seconds_per_path = dict(serial_seconds_per_path)
        if not (math.isfinite(progress_interval) and progress_interval > 0.0):
            raise RunnerError("the progress interval is a positive number of seconds")
        self.progress_interval = min(progress_interval, PROGRESS_INTERVAL_SECONDS)
        self.max_in_flight = (
            max(1, self.workers + 2) if max_in_flight is None else max(1, int(max_in_flight))
        )

    def run(
        self,
        groups: Sequence[DesignGroup],
        plans: Mapping[str, PlanSpec | Sequence[PlanSpec]],
        *,
        budgets: Mapping[str, Budget] | None = None,
        manifest: ManifestInputs | None = None,
        guard: Guard | None = None,
        stop_after_seconds: float | None = None,
        submission_seed: int | None = None,
        external_progress: Callable[[], Sequence[ProgressGroup]] | None = None,
    ) -> StudyOutcome:
        """Compute every cell of the groups on its plans, resuming from stored work.

        Args:
            groups: Design groups; a cell held by several groups is computed once and its
                cost charged to the first group that holds it.
            plans: Plans of every stochastic cell by cell key: one plan or several, given
                or deferred. Deterministic cells take none.
            budgets: Budget of each group by identifier; no limit for a group not named.
            manifest: Inputs of the run manifest; none is written when None.
            guard: Computing guard; none when None.
            stop_after_seconds: Stop submitting pieces after this many seconds; the
                session then ends when running pieces finish, and unfinished cells stay
                resumable.
            submission_seed: Shuffles the submission order among pieces of equal
                priority; results never depend on it.
            external_progress: Progress of other work the coordinator reports in the same
                file (for example reverse-stress searches).

        Raises:
            RunnerError: If a plan is missing, differs from the stored one or cannot be
                met, or a piece cannot be computed or stored consistently.
        """
        session = _Session(
            self,
            groups,
            plans,
            budgets or {},
            guard,
            stop_after_seconds,
            submission_seed,
            external_progress,
        )
        return session.execute(manifest)

    def progress_groups(
        self,
        groups: Sequence[DesignGroup],
        plans: Mapping[str, PlanSpec | Sequence[PlanSpec]],
        *,
        seconds_per_path: Mapping[str, float] | None = None,
    ) -> tuple[ProgressGroup, ...]:
        """Progress of the cells of the groups from what is stored, without computing
        anything: the entries the progress file gives each group.

        Args:
            groups: Design groups.
            plans: Their plans, as for ``run``.
            seconds_per_path: Cost of a path by cost class; measured from the stored timing
                of these cells where there is any, the prior cost otherwise.
        """
        session = _Session(self, groups, plans, {}, None, None, None, None)
        for track in session.tracks.values():
            session.load(track, persist=False)
            if track.cell.stochastic:
                session.resolve_stored(track)
            session.mark_finished(track)
        session.measure_rates()
        if seconds_per_path is not None:
            session.rates.update(seconds_per_path)
        found, _ = session.progress_groups()
        return tuple(found)

    def projection(
        self,
        groups: Sequence[DesignGroup],
        plans: Mapping[str, PlanSpec | Sequence[PlanSpec]],
        *,
        occupancy: float,
        seconds_per_path: Mapping[str, float] | None = None,
    ) -> Projection:
        """Remaining machine and wall time of the cells of the groups from what is stored,
        without computing anything: unresolved deferred plans count their expected paths.

        Args:
            groups: Design groups of the pending cells.
            plans: Their plans, as for ``run``.
            occupancy: Worker-seconds per second of elapsed time at the working number of
                workers, as measured.
            seconds_per_path: Cost of a path by policy class; measured from the stored
                timing of these cells where there is any, the prior cost otherwise.
        """
        session = _Session(self, groups, plans, {}, None, None, None, None)
        for track in session.tracks.values():
            session.load(track, persist=False)
            if track.cell.stochastic:
                session.resolve_stored(track)
            session.mark_finished(track)
        session.measure_rates()
        rates = dict(session.rates)
        if seconds_per_path is not None:
            rates.update(seconds_per_path)
        remaining: dict[str, int] = {}
        for track in session.tracks.values():
            remaining[track.kind] = remaining.get(track.kind, 0) + session.remaining_paths(track)
        return project(
            remaining,
            rates,
            occupancy,
            self.workers,
            measured=session.measured if seconds_per_path is None else (),
        )


class _Session:
    """One session of the study runner."""

    def __init__(
        self,
        runner: StudyRunner,
        groups: Sequence[DesignGroup],
        plans: Mapping[str, PlanSpec | Sequence[PlanSpec]],
        budgets: Mapping[str, Budget],
        guard: Guard | None,
        stop_after_seconds: float | None,
        submission_seed: int | None,
        external_progress: Callable[[], Sequence[ProgressGroup]] | None,
    ) -> None:
        self.runner = runner
        self.store = runner.store
        self.groups = tuple(groups)
        if len({g.id for g in self.groups}) != len(self.groups):
            raise RunnerError("group identifiers are distinct")
        unknown = set(budgets) - {g.id for g in self.groups}
        if unknown:
            raise RunnerError(f"budgets name unknown groups: {sorted(unknown)}")
        self.budgets = budgets
        self.tracks: dict[str, _Track] = {}
        self.contrasts: dict[str, Contrast] = {}
        self._build_tracks(plans)
        self.members: dict[str, list[_Track]] = {
            g.id: [self.tracks[c.key] for c in g.cells] for g in self.groups
        }
        self.charged: dict[str, list[_Track]] = {
            g.id: [t for t in self.members[g.id] if t.home == g.id] for g in self.groups
        }
        self.group_spent: dict[str, float] = {g.id: 0.0 for g in self.groups}
        self.guard = guard
        self.guard_outcome: GuardOutcome | None = None
        self.halted = False
        self.stop_after = stop_after_seconds
        self.shuffle = random.Random(submission_seed) if submission_seed is not None else None
        self.external_progress = external_progress
        self.heap: list[tuple[tuple[float, ...], int, PieceJob]] = []
        self.counter = itertools.count()
        self.dirty: dict[str, None] = {}
        self.started = time.perf_counter()
        self.started_at = now_iso()
        self.session_seconds = 0.0
        self.session_paths = 0
        self.class_seconds: dict[str, float] = {}
        self.class_paths: dict[str, int] = {}
        self.running_since: dict[tuple[str, str], float] = {}
        self.last_progress = -math.inf
        self.progress: Progress | None = None
        self.rates: dict[str, float] = dict(PRIOR_SECONDS_PER_PATH)
        self.measured: tuple[str, ...] = ()

    # Setup ---------------------------------------------------------------------------

    def _build_tracks(self, plans: Mapping[str, PlanSpec | Sequence[PlanSpec]]) -> None:
        for group_index, group in enumerate(self.groups):
            budget = self.budgets.get(group.id, Budget())
            for cell in group.cells:
                if cell.key in self.tracks:
                    continue
                specs = _specs(plans[cell.key]) if cell.key in plans else ()
                if cell.stochastic and not specs:
                    raise RunnerError(f"stochastic cell {cell.short_hash} is given no plan")
                if not cell.stochastic and specs:
                    raise RunnerError(f"deterministic cell {cell.short_hash} takes no plan")
                names = [spec.name for spec in specs]
                if len(set(names)) != len(names):
                    raise RunnerError(f"plans of {cell.short_hash} have distinct names")
                if sum(1 for s in specs if isinstance(s, PathPlan) and s.contiguous) > 1:
                    raise RunnerError(f"cell {cell.short_hash} has at most one block plan")
                self.tracks[cell.key] = _Track(
                    cell=cell,
                    index=len(self.tracks),
                    group_index=group_index,
                    home=group.id,
                    budget=budget.cell_machine_seconds,
                    specs=specs,
                )
            for contrast in group.contrasts:
                if contrast.base.stochastic and contrast.other.stochastic:
                    self.contrasts.setdefault(contrast.key, contrast)
        extra = set(plans) - set(self.tracks)
        if extra:
            raise RunnerError(f"plans name {len(extra)} cells that are in no group")
        for key, contrast in self.contrasts.items():
            self.tracks[contrast.base.key].contrasts.append(key)
            self.tracks[contrast.other.key].contrasts.append(key)
        for track in self.tracks.values():
            for spec in track.specs:
                if isinstance(spec, PathPlan):
                    continue
                for cell, name in spec.requires:
                    required = self.tracks.get(cell.key)
                    if required is not None:
                        if name not in {s.name for s in required.specs}:
                            raise RunnerError(
                                f"{track.cell.short_hash} needs plan {name} of "
                                f"{cell.short_hash}, which is not given"
                            )
                        required.dependents.add(track.cell.key)
                        continue
                    plan = stored_plan(self.store, cell, name)
                    if plan is None or not plan_complete(self.store, cell, plan):
                        raise RunnerError(
                            f"{track.cell.short_hash} needs plan {name} of {cell.short_hash}, "
                            "which is neither in the session nor stored"
                        )

    def load(self, track: _Track, *, persist: bool = True) -> None:
        """Read what is stored of a cell: plans, chunks, pieces, timing and faults."""
        cell = track.cell
        if persist:
            self.store.register(cell)
        if not cell.stochastic:
            track.single_done = self.store.has_chunk(cell, PathRole.FINAL, 0, ChunkSpan(0, 1))
        for spec in track.specs:
            stored = stored_plan(self.store, cell, spec.name)
            if isinstance(spec, PathPlan):
                if stored is not None and stored.digest != spec.digest:
                    raise RunnerError(
                        f"plan {spec.name} of {cell.short_hash} differs from the stored plan"
                    )
                if stored is None and persist:
                    self.store.write_state(cell, plan_state_name(spec.name), spec.as_state())
                self._add_plan(track, spec, persist=persist)
            elif stored is not None:
                self._add_plan(track, stored, persist=persist)
        timing = self.store.read_state(cell, STATE_TIMING)
        pieces = timing.get("pieces") if timing else None
        if isinstance(pieces, Mapping):
            track.timing = {
                str(name): dict(entry)
                for name, entry in pieces.items()
                if isinstance(entry, Mapping)
            }
        faults = self.store.read_state(cell, STATE_FAULTS)
        stored_faults = faults.get("pieces") if faults else None
        if isinstance(stored_faults, Mapping):
            track.faults = {
                str(name): [dict(item) for item in entries if isinstance(item, Mapping)]
                for name, entries in stored_faults.items()
                if isinstance(entries, list)
            }
        status = self.store.read_state(cell, STATE_STATUS)
        if status and status.get("state") == str(CellStatus.RUNNING):
            track.status = CellStatus.RUNNING

    def resolve_stored(self, track: _Track) -> None:
        """Add the stored resolution of every deferred plan not yet added, without
        resolving anything new."""
        for spec in track.specs:
            if spec.name in track.plans or isinstance(spec, PathPlan):
                continue
            stored = stored_plan(self.store, track.cell, spec.name)
            if stored is not None:
                self._add_plan(track, stored, persist=False)

    def mark_finished(self, track: _Track) -> None:
        """Take a cell's stored status: done when every plan is resolved and complete (its
        single path for a deterministic cell), not computed when so recorded."""
        status = self.store.read_state(track.cell, STATE_STATUS)
        if status and status.get("state") == str(CellStatus.NOT_COMPUTED):
            track.status = CellStatus.NOT_COMPUTED
            track.reason = str(status.get("reason") or "")
            return
        if not track.cell.stochastic:
            if track.single_done:
                track.status = CellStatus.DONE
            return
        if track.resolved() and all(p.complete for p in track.plans.values()):
            track.status = CellStatus.DONE

    def _add_plan(self, track: _Track, plan: PathPlan, *, persist: bool) -> None:
        cell = track.cell
        if plan.contiguous and any(p.plan.contiguous for p in track.plans.values()):
            raise RunnerError(f"cell {cell.short_hash} has at most one block plan")
        ptrack = _PlanTrack(plan, plan_chunks(plan))
        directory = self.store.cell_directory(cell)
        for span in ptrack.chunks:
            if plan.contiguous:
                stored = self.store.has_chunk(cell, PathRole.FINAL, 0, span)
            else:
                stored = plan_file(
                    self.store, cell, "select", plan, span.start, span.count
                ).is_file()
            if stored:
                ptrack.done.add(span.start)
        if directory.is_dir():
            for path in sorted(directory.glob("*.npy")):
                match = _PLAN_FILE.fullmatch(path.name)
                if (
                    match is None
                    or match[2] != "piece"
                    or match[3] != plan.short_digest
                    or int(match[1]) != SUMMARY_SCHEMA_VERSION
                ):
                    continue
                start, count = int(match[4]), int(match[5])
                chunk = (start // CHUNK_PATHS) * CHUNK_PATHS
                if start + count > plan.path_count or start + count > chunk + CHUNK_PATHS:
                    continue
                if chunk in ptrack.done:
                    if persist:
                        path.unlink(missing_ok=True)
                    continue
                ptrack.pieces[start] = count
        track.plans[plan.name] = ptrack

    # Requirements and plans ----------------------------------------------------------

    def _requirement(self, cell: Cell, name: str) -> tuple[str, str]:
        """State of a required plan: ``complete``, ``pending`` or ``not_computed`` with a
        reason."""
        track = self.tracks.get(cell.key)
        if track is None:
            return "complete", ""
        if track.status is CellStatus.NOT_COMPUTED:
            return "not_computed", f"needed cell {cell.short_hash} was not computed"
        ptrack = track.plans.get(name)
        if ptrack is not None and ptrack.complete:
            return "complete", ""
        return "pending", ""

    def _resolve(self, track: _Track) -> bool:
        """Resolve every deferred plan whose requirements are met; False when the cell
        cannot be computed."""
        for spec in track.specs:
            if spec.name in track.plans or isinstance(spec, PathPlan):
                continue
            states = [self._requirement(cell, name) for cell, name in spec.requires]
            failed = [reason for state, reason in states if state == "not_computed"]
            if failed:
                self._not_computed(track, failed[0])
                return False
            if any(state == "pending" for state, _ in states):
                continue
            try:
                plan = spec.resolve(self.store)
            except (SamplingError, StorageError, RunnerError, ValueError) as exc:
                raise RunnerError(
                    f"plan {spec.name} of {track.cell.short_hash} cannot be resolved: {exc}"
                ) from exc
            if not isinstance(plan, PathPlan) or plan.name != spec.name:
                raise RunnerError(f"deferred plan {spec.name} resolved to another plan")
            self.store.write_state(track.cell, plan_state_name(plan.name), plan.as_state())
            self._add_plan(track, plan, persist=True)
        return True

    # Pieces --------------------------------------------------------------------------

    def _tiling(self, ptrack: _PlanTrack, chunk: ChunkSpan) -> list[tuple[int, int, bool]]:
        """Pieces that tile a chunk: stored pieces where they start, new pieces of
        ``piece_paths`` paths in the gaps; each as (start, count, stored)."""
        stops = sorted(s for s in ptrack.pieces if chunk.start <= s < chunk.stop)
        tiles: list[tuple[int, int, bool]] = []
        position = chunk.start
        while position < chunk.stop:
            stored = ptrack.pieces.get(position)
            if stored is not None and position + stored <= chunk.stop:
                tiles.append((position, stored, True))
                position += stored
                continue
            following = [s for s in stops if s > position] + [chunk.stop]
            count = min(self.runner.piece_paths, following[0] - position)
            tiles.append((position, count, False))
            position += count
        return tiles

    def _assemble(self, track: _Track, ptrack: _PlanTrack, chunk: ChunkSpan) -> bool:
        """Assemble a chunk from its stored pieces; False while pieces are missing."""
        if chunk.start in ptrack.done:
            return True
        tiles = self._tiling(ptrack, chunk)
        if not all(stored for _, _, stored in tiles):
            return False
        plan = ptrack.plan
        cell = track.cell
        ids = plan.path_ids
        parts = [
            _read_rows(
                plan_file(self.store, cell, "piece", plan, start, count),
                ids[start : start + count],
            )
            for start, count, _ in tiles
        ]
        rows: SummaryArray = np.concatenate(parts)
        if plan.contiguous:
            self.store.write_chunk(cell, PathRole.FINAL, 0, chunk, rows)
        else:
            _write_rows(
                plan_file(self.store, cell, "select", plan, chunk.start, chunk.count),
                rows,
                ids[chunk.start : chunk.stop],
            )
        ptrack.done.add(chunk.start)
        for start in [s for s in ptrack.pieces if chunk.start <= s < chunk.stop]:
            count = ptrack.pieces.pop(start)
            plan_file(self.store, cell, "piece", plan, start, count).unlink(missing_ok=True)
        return True

    def _priority(self, track: _Track, job: PieceJob) -> tuple[float, ...]:
        shuffle = self.shuffle.random() if self.shuffle is not None else 0.0
        return (
            float(track.group_index),
            -self._seconds_per_path(track),
            shuffle,
            float(track.index),
            float(job.start),
        )

    def _push(self, track: _Track, job: PieceJob) -> None:
        heapq.heappush(self.heap, (self._priority(track, job), next(self.counter), job))

    def _schedule(self, track: _Track) -> None:
        if track.finished:
            return
        if not track.cell.stochastic:
            if not track.single_done and not track.single_in_flight:
                track.single_in_flight = True
                self._push(track, PieceJob(track.cell.key, None, 0, 0, 1))
            return
        for ptrack in track.plans.values():
            for chunk in ptrack.chunks:
                if chunk.start in ptrack.done:
                    continue
                for start, count, stored in self._tiling(ptrack, chunk):
                    if stored or start in ptrack.in_flight:
                        continue
                    ptrack.in_flight.add(start)
                    self._push(
                        track, PieceJob(track.cell.key, ptrack.plan, chunk.start, start, count)
                    )

    # Decisions -------------------------------------------------------------------------

    def _touch(self, track: _Track) -> None:
        self.dirty[track.cell.key] = None

    def _settle(self) -> None:
        """Take every decision the stored work allows, for every cell touched."""
        while self.dirty:
            key = next(iter(self.dirty))
            del self.dirty[key]
            self._advance(self.tracks[key])

    def _advance(self, track: _Track) -> None:
        if track.finished:
            return
        if not track.cell.stochastic:
            if track.single_done:
                self._done(track)
            else:
                self._schedule(track)
            return
        while True:
            if not self._resolve(track):
                return
            completed = False
            for ptrack in list(track.plans.values()):
                before = ptrack.complete
                for chunk in ptrack.chunks:
                    self._assemble(track, ptrack, chunk)
                completed = completed or (ptrack.complete and not before)
            if not completed:
                break
            for key in track.dependents:
                if key != track.cell.key:
                    self._touch(self.tracks[key])
        if track.resolved() and all(p.complete for p in track.plans.values()):
            self._done(track)
            return
        self._schedule(track)

    def _done(self, track: _Track) -> None:
        self._set_status(track, CellStatus.DONE)
        if track.cell.stochastic:
            self._write_precision(track)
            for key in track.contrasts:
                contrast = self.contrasts[key]
                partner = self.tracks[
                    contrast.other.key if contrast.base.key == track.cell.key else contrast.base.key
                ]
                if partner.status is CellStatus.DONE:
                    self._write_precision(partner)
        for key in track.dependents:
            if key != track.cell.key:
                self._touch(self.tracks[key])

    def _not_computed(self, track: _Track, reason: str) -> None:
        if track.finished:
            return
        self._set_status(track, CellStatus.NOT_COMPUTED, reason)
        for key in track.dependents:
            if key != track.cell.key:
                self._touch(self.tracks[key])

    def _check_budgets(self, track: _Track) -> None:
        if not track.finished and track.budget is not None and track.spent() >= track.budget:
            self._not_computed(
                track,
                f"cell budget of {track.budget:.0f} machine seconds spent "
                f"({track.spent():.0f}) before the cell finished",
            )
        budget = self.budgets.get(track.home)
        if budget is None or budget.group_machine_seconds is None:
            return
        spent = self.group_spent.get(track.home, 0.0)
        if spent >= budget.group_machine_seconds:
            for item in self.charged[track.home]:
                self._not_computed(
                    item,
                    f"group budget of {budget.group_machine_seconds:.0f} machine seconds "
                    f"spent ({spent:.0f}) before the cell finished",
                )

    # States ----------------------------------------------------------------------------

    def _set_status(self, track: _Track, status: CellStatus, reason: str = "") -> None:
        if track.status is status and track.reason == reason:
            return
        track.status = status
        track.reason = reason
        self.store.write_state(
            track.cell, STATE_STATUS, {"state": str(track.status), "reason": track.reason}
        )

    def _write_timing(self, track: _Track) -> None:
        by_plan: dict[str, dict[str, float]] = {}
        for name, entry in sorted(track.timing.items()):
            label = name.split(":", 1)[0]
            bucket = by_plan.setdefault(label, {"machine_seconds": 0.0, "path_runs": 0.0})
            bucket["machine_seconds"] += _number(entry.get("machine_seconds"))
            bucket["path_runs"] += _number(entry.get("path_runs"))
        self.store.write_state(
            track.cell,
            STATE_TIMING,
            {
                "machine_seconds": track.spent(),
                "path_runs": track.path_runs(),
                "by_plan": {
                    label: {
                        "machine_seconds": bucket["machine_seconds"],
                        "path_runs": int(bucket["path_runs"]),
                    }
                    for label, bucket in by_plan.items()
                },
                "pieces": track.timing,
            },
        )

    def _write_precision(self, track: _Track) -> None:
        cell = track.cell
        plans: dict[str, object] = {}
        rows: dict[str, SummaryArray] = {}
        for name, ptrack in sorted(track.plans.items()):
            rows[name] = read_plan_rows(self.store, cell, ptrack.plan)
            plans[name] = plan_precision(ptrack.plan, rows[name])
        contrasts: dict[str, object] = {}
        for key in sorted(track.contrasts):
            contrast = self.contrasts[key]
            base = self.tracks[contrast.base.key]
            other = self.tracks[contrast.other.key]
            if base.status is not CellStatus.DONE or other.status is not CellStatus.DONE:
                continue
            contrasts[key] = self._contrast_precision(contrast, base, other)
        self.store.write_state(cell, STATE_PRECISION, {"plans": plans, "contrasts": contrasts})

    def _contrast_precision(
        self, contrast: Contrast, base: _Track, other: _Track
    ) -> dict[str, object]:
        record: dict[str, object] = {
            "factor": str(contrast.factor),
            "base": contrast.base.hash,
            "other": contrast.other.hash,
        }
        paired_defaults = (DefaultMode.FORCED, DefaultMode.SUPPRESSED)
        if any(cell.default.mode in paired_defaults for cell in (contrast.base, contrast.other)):
            record["paired"] = None
            record["reason"] = "an arm carries the conditional default weights"
            return record
        base_plan = next((p.plan for p in base.plans.values() if p.plan.contiguous), None)
        other_plan = next((p.plan for p in other.plans.values() if p.plan.contiguous), None)
        if base_plan is None or other_plan is None:
            record["paired"] = None
            record["reason"] = "an arm is a sample; its weights are in the stored sample design"
            return record
        common = min(base_plan.path_count, other_plan.path_count)
        first = read_plan_rows(self.store, base.cell, base_plan)[:common]
        second = read_plan_rows(self.store, other.cell, other_plan)[:common]
        record["common_paths"] = common
        try:
            record["paired"] = paired_precision(first, second).as_record()
        except SamplingError as exc:
            record["paired"] = None
            record["reason"] = str(exc)
        return record

    # Outcomes --------------------------------------------------------------------------

    def _apply(self, outcome: PieceOutcome) -> None:
        job = outcome.job
        track = self.tracks[job.cell_key]
        track.running.discard(job.name)
        self.running_since.pop((job.cell_key, job.name), None)
        if job.plan is None:
            track.single_done = True
            track.single_in_flight = False
        else:
            ptrack = track.plans[job.plan.name]
            ptrack.in_flight.discard(job.start)
            ptrack.pieces[job.start] = job.count
        track.timing[job.name] = {
            "machine_seconds": outcome.machine_seconds,
            "path_runs": job.count,
            "statuses": list(outcome.statuses),
            "events": outcome.events,
            "numerical_events": outcome.numerical_events,
            "timed": True,
            "isolated": outcome.isolated,
            "workers": self.runner.workers,
        }
        kind = track.kind
        self.class_seconds[kind] = self.class_seconds.get(kind, 0.0) + outcome.machine_seconds
        self.class_paths[kind] = self.class_paths.get(kind, 0) + job.count
        self.session_seconds += outcome.machine_seconds
        self.session_paths += job.count
        self.group_spent[track.home] += outcome.machine_seconds
        self._write_timing(track)
        if outcome.faults:
            track.faults[job.name] = [fault.as_record() for fault in outcome.faults]
            self.store.write_state(track.cell, STATE_FAULTS, {"pieces": track.faults})
        self._touch(track)
        self._settle()
        self._check_budgets(track)
        self._settle()
        self._check_guard()

    # Estimates, guard and progress -----------------------------------------------------

    def _seconds_per_path(self, track: _Track) -> float:
        return self.rates.get(track.kind, PRIOR_SECONDS_PER_PATH["rule"])

    def measure_rates(self) -> None:
        """Cost of a path by policy class from the timed pieces of these cells."""
        seconds: dict[str, float] = {}
        paths: dict[str, float] = {}
        for track in self.tracks.values():
            for entry in track.timing.values():
                if entry.get("timed") is False:
                    continue
                seconds[track.kind] = seconds.get(track.kind, 0.0) + _number(
                    entry.get("machine_seconds")
                )
                paths[track.kind] = paths.get(track.kind, 0.0) + _number(entry.get("path_runs"))
        rates = dict(PRIOR_SECONDS_PER_PATH)
        measured: list[str] = []
        for kind, total in paths.items():
            if total > 0 and seconds[kind] > 0.0:
                rates[kind] = seconds[kind] / total
                measured.append(kind)
        self.rates = rates
        self.measured = tuple(sorted(measured))

    def remaining_paths(self, track: _Track) -> int:
        """Path runs a cell still needs; deferred plans count their expected paths."""
        if track.finished:
            return 0
        if not track.cell.stochastic:
            return 0 if track.single_done else 1
        remaining = 0
        for spec in track.specs:
            ptrack = track.plans.get(spec.name)
            if ptrack is None:
                if not isinstance(spec, PathPlan):
                    remaining += max(0, int(spec.expected_paths))
                continue
            for chunk in ptrack.chunks:
                if chunk.start in ptrack.done:
                    continue
                covered = sum(
                    count
                    for start, count in ptrack.pieces.items()
                    if chunk.start <= start < chunk.stop
                )
                remaining += max(0, chunk.count - covered)
        return remaining

    def _occupancy(self, now: float) -> float:
        workers = self.runner.workers
        if workers == 0:
            return 1.0
        wall = now - self.started
        running = sorted(self.running_since.values())[:workers]
        busy = self.session_seconds + math.fsum(now - since for since in running)
        if wall <= 0.0 or busy <= 0.0:
            return float(workers)
        return min(float(workers), busy / wall)

    def _external(self) -> tuple[ProgressGroup, ...]:
        return tuple(self.external_progress()) if self.external_progress is not None else ()

    def _projection(self, now: float) -> Projection:
        self.measure_rates()
        remaining: dict[str, int] = {}
        for track in self.tracks.values():
            remaining[track.kind] = remaining.get(track.kind, 0) + self.remaining_paths(track)
        extra = math.fsum(g.machine_seconds_remaining_estimate for g in self._external())
        return project(
            remaining,
            self.rates,
            self._occupancy(now),
            self.runner.workers,
            measured=self.measured,
            extra_machine_seconds=extra,
        )

    def _throughput(self) -> Throughput:
        return Throughput(
            workers=self.runner.workers,
            path_runs=self.session_paths,
            machine_seconds=self.session_seconds,
            wall_seconds=time.perf_counter() - self.started,
            class_path_runs=dict(self.class_paths),
            class_machine_seconds=dict(self.class_seconds),
        )

    def _check_guard(self) -> None:
        guard = self.guard
        if guard is None or self.guard_outcome is not None:
            return
        now = time.perf_counter()
        elapsed = now - self.started
        if elapsed < guard.measure_seconds:
            return
        projection = self._projection(now)
        total = elapsed + projection.wall_seconds
        stopped = total > guard.limit_seconds
        self.guard_outcome = GuardOutcome(
            elapsed_seconds=elapsed,
            projection=projection,
            projected_total_seconds=total,
            limit_seconds=guard.limit_seconds,
            stopped=stopped,
            throughput=self._throughput(),
        )
        self.halted = stopped

    def _group_status(self, members: Sequence[_Track]) -> GroupStatus:
        done = sum(1 for t in members if t.status is CellStatus.DONE)
        not_computed = sum(1 for t in members if t.status is CellStatus.NOT_COMPUTED)
        if done + not_computed == len(members):
            return GroupStatus.NOT_COMPUTED if members and done == 0 else GroupStatus.DONE
        if any(t.timing or t.running or t.finished for t in members):
            return GroupStatus.RUNNING
        return GroupStatus.PENDING

    def progress_groups(self) -> tuple[list[ProgressGroup], float]:
        """Progress of every group of the session, with the remaining machine seconds."""
        groups: list[ProgressGroup] = []
        remaining_seconds = 0.0
        for group in self.groups:
            members = self.members[group.id]
            charged = self.charged[group.id]
            remaining = {t.cell.key: self.remaining_paths(t) for t in charged}
            seconds = math.fsum(remaining[t.cell.key] * self._seconds_per_path(t) for t in charged)
            remaining_seconds += seconds
            groups.append(
                ProgressGroup(
                    id=group.id,
                    title=group.title,
                    cells_total=len(members),
                    cells_done=sum(1 for t in members if t.status is CellStatus.DONE),
                    cells_not_computed=sum(
                        1 for t in members if t.status is CellStatus.NOT_COMPUTED
                    ),
                    path_runs_done=sum(t.path_runs() for t in charged),
                    path_runs_remaining_estimate=sum(remaining.values()),
                    machine_seconds_done=math.fsum(t.spent() for t in charged),
                    machine_seconds_remaining_estimate=seconds,
                    status=self._group_status(members),
                )
            )
        return groups, remaining_seconds

    def _write_progress(self, state: ProgressState) -> Progress:
        now = time.perf_counter()
        self.measure_rates()
        groups, remaining_seconds = self.progress_groups()
        external = self._external()
        groups.extend(external)
        remaining_seconds += math.fsum(g.machine_seconds_remaining_estimate for g in external)
        progress = Progress(
            updated_at=now_iso(),
            workers=self.runner.workers,
            state=state,
            groups=tuple(groups),
            wall_seconds_remaining_estimate=remaining_seconds / self._occupancy(now),
        )
        self.store.write_progress(progress)
        self.progress = progress
        self.last_progress = now
        return progress

    def _progress_due(self) -> bool:
        return time.perf_counter() - self.last_progress >= self.runner.progress_interval

    # Execution -------------------------------------------------------------------------

    def _next_piece(self) -> PieceJob | None:
        while self.heap:
            _, _, job = heapq.heappop(self.heap)
            track = self.tracks[job.cell_key]
            if track.finished:
                continue
            if track.status is CellStatus.PENDING:
                self._set_status(track, CellStatus.RUNNING)
            track.running.add(job.name)
            self.running_since[(job.cell_key, job.name)] = time.perf_counter()
            return job
        return None

    def _stopping(self) -> bool:
        if self.halted:
            return True
        return self.stop_after is not None and time.perf_counter() - self.started >= self.stop_after

    def execute(self, manifest_inputs: ManifestInputs | None) -> StudyOutcome:
        for track in self.tracks.values():
            self.load(track)
        self.measure_rates()
        for group in self.groups:
            self.group_spent[group.id] = math.fsum(t.spent() for t in self.charged[group.id])
        for track in self.tracks.values():
            self._touch(track)
        self._settle()
        for track in self.tracks.values():
            self._check_budgets(track)
        self._settle()
        self._write_progress(ProgressState.RUNNING)
        try:
            stopped = self._serial() if self.runner.workers == 0 else self._parallel()
        except BaseException:
            self._write_progress(ProgressState.IDLE)
            raise
        unfinished = any(not t.finished for t in self.tracks.values())
        state = ProgressState.IDLE if unfinished else ProgressState.FINISHED
        progress = self._write_progress(state)
        throughput = self._throughput()
        manifest = self._manifest(manifest_inputs, throughput)
        self._run_record(throughput, manifest, state)
        cells = {
            key: CellOutcome(
                cell=t.cell,
                status=t.status,
                reason=t.reason or ("" if t.finished else "not finished in this session"),
                path_count=t.path_count(),
                plans=tuple(sorted(t.plans)),
                machine_seconds=t.spent(),
            )
            for key, t in self.tracks.items()
        }
        return StudyOutcome(
            cells, throughput, progress, manifest, stopped or unfinished, self.guard_outcome
        )

    def _serial(self) -> bool:
        context = _WorkerContext(self.store, self.runner.resolver_factory, None)
        while True:
            if self._stopping():
                return True
            job = self._next_piece()
            if job is None:
                return False
            self._apply(_piece(context, job))
            if self._progress_due():
                self._write_progress(ProgressState.RUNNING)

    def _submit(
        self,
        pool: cf.ProcessPoolExecutor,
        in_flight: dict[cf.Future[PieceOutcome], PieceJob],
    ) -> None:
        while len(in_flight) < self.runner.max_in_flight and not self._stopping():
            job = self._next_piece()
            if job is None:
                return
            in_flight[pool.submit(_piece_job, job)] = job

    def _parallel(self) -> bool:
        runner = self.runner
        pool = _spawn_pool(runner.workers, self.store, runner.resolver_factory, None)
        in_flight: dict[cf.Future[PieceOutcome], PieceJob] = {}
        try:
            while True:
                self._submit(pool, in_flight)
                if not in_flight:
                    return self._stopping()
                due = self.last_progress + runner.progress_interval - time.perf_counter()
                done, _ = cf.wait(
                    tuple(in_flight), timeout=max(0.0, due), return_when=cf.FIRST_COMPLETED
                )
                broken: list[PieceJob] = []
                for future in done:
                    job = in_flight.pop(future)
                    try:
                        outcome = future.result()
                    except BrokenProcessPool:
                        broken.append(job)
                        continue
                    except Exception as error:
                        raise RunnerError(
                            f"piece {job.name} of cell {Cell.from_key(job.cell_key).short_hash} "
                            f"could not be computed and stored: {_message(error)}"
                        ) from error
                    self._apply(outcome)
                if broken:
                    broken.extend(in_flight.values())
                    in_flight.clear()
                    _stop_pool(pool)
                    for outcome in self._isolated(broken):
                        self._apply(outcome)
                    pool = _spawn_pool(runner.workers, self.store, runner.resolver_factory, None)
                self._check_guard()
                if self._progress_due():
                    self._write_progress(ProgressState.RUNNING)
        except BaseException:
            _stop_pool(pool)
            raise
        finally:
            pool.shutdown(wait=True)

    def _isolated(self, jobs: Sequence[PieceJob]) -> list[PieceOutcome]:
        """Run pieces after a worker process ended abnormally, each alone in its own
        process and all at once; a piece whose own process also ends abnormally is stored
        with every path at the computational-error status and a fault saying why."""
        started = time.perf_counter()
        runs: list[tuple[PieceJob, cf.ProcessPoolExecutor, cf.Future[PieceOutcome]]] = []
        try:
            for job in jobs:
                pool = _spawn_pool(1, self.store, self.runner.resolver_factory, None)
                runs.append((job, pool, pool.submit(_piece_job, job)))
            outcomes: list[PieceOutcome] = []
            for job, _, future in runs:
                try:
                    outcomes.append(replace(future.result(), isolated=True))
                except BrokenProcessPool as error:
                    outcomes.append(self._abandoned_piece(job, error, started))
            return outcomes
        finally:
            for _, pool, _ in runs:
                _stop_pool(pool)

    def _abandoned_piece(self, job: PieceJob, error: BaseException, started: float) -> PieceOutcome:
        cell = Cell.from_key(job.cell_key)
        ids = [int(v) for v in job.path_ids]
        rows = summary_array([unavailable_row(pid, PathStatus.COMPUTATIONAL_ERROR) for pid in ids])
        fault = PathFault(
            ids[0],
            ids[-1],
            str(PathStatus.COMPUTATIONAL_ERROR),
            type(error).__name__,
            "the worker process ended abnormally while computing these paths",
        )
        _store_piece(self.store, cell, job, rows)
        outcome = _outcome(job, BlockResult(rows, (fault,)), time.perf_counter() - started)
        return replace(outcome, isolated=True)

    # Records -----------------------------------------------------------------------------

    def _status_totals(self) -> dict[str, int]:
        totals = [0] * len(_STATUS_NAMES)
        for track in self.tracks.values():
            for entry in track.timing.values():
                counts = entry.get("statuses")
                if isinstance(counts, list):
                    for index, value in enumerate(counts[: len(totals)]):
                        totals[index] += int(_number(value))
        return dict(zip(_STATUS_NAMES, totals, strict=True))

    def _diagnostics(self, throughput: Throughput) -> dict[str, object]:
        self.measure_rates()
        return {
            "session": throughput.as_record(self.runner.serial_seconds_per_path),
            "seconds_per_path": dict(self.rates),
            "measured_classes": list(self.measured),
            "piece_paths": self.runner.piece_paths,
            "guard": None if self.guard_outcome is None else self.guard_outcome.as_record(),
        }

    def _manifest(
        self, inputs: ManifestInputs | None, throughput: Throughput
    ) -> RunManifest | None:
        if inputs is None:
            return None
        seeds = dict(inputs.seeds) if inputs.seeds is not None else {"principal": ROOT_SEED}
        manifest = RunManifest.create(
            configuration_hash=inputs.configuration_hash,
            parameter_hash=inputs.parameter_hash,
            protocol_checksum=inputs.protocol_checksum,
            seeds=seeds,
            code_version=inputs.code_version,
            solver_options=inputs.solver_options,
            solver_diagnostics={"runner": self._diagnostics(throughput)},
            inputs=inputs.inputs,
        )
        manifest = replace(manifest, status_counts=self._status_totals())
        self.store.write_record(manifest.envelope(), manifest.run_id[:16])
        return manifest

    def _run_record(
        self, throughput: Throughput, manifest: RunManifest | None, state: ProgressState
    ) -> None:
        counts = {str(status): 0 for status in CellStatus}
        for track in self.tracks.values():
            counts[str(track.status)] += 1
        payload: dict[str, object] = {
            "started_at": self.started_at,
            "finished_at": now_iso(),
            "state": str(state),
            "diagnostics": self._diagnostics(throughput),
            "cells": counts,
            "statuses": self._status_totals(),
            "groups": [g.as_record() for g in self.progress.groups] if self.progress else [],
        }
        stamp = re.sub(r"[^0-9]", "", self.started_at)[:14]
        envelope = Envelope(RUN_RECORD_KIND, 1, manifest.run_id if manifest else "", payload)
        self.store.write_record(envelope, f"session-{stamp}", published=False)


__all__ = [
    "DETERMINISTIC_PIECE",
    "GUARD_LIMIT_SECONDS",
    "GUARD_MEASURE_SECONDS",
    "PATH_OPTIONS",
    "PIECE_PATHS",
    "PLAN_STATE_PREFIX",
    "PRIOR_SECONDS_PER_PATH",
    "RUN_RECORD_KIND",
    "SCENARIO_SUFFIX",
    "STATE_FAULTS",
    "STATE_PRECISION",
    "STATE_STATUS",
    "STATE_TIMING",
    "Arm",
    "BlockResult",
    "Budget",
    "CellOutcome",
    "CellStatus",
    "DeferredPlan",
    "Guard",
    "GuardOutcome",
    "ManifestInputs",
    "PairedRunResult",
    "PathFault",
    "PathInputs",
    "PieceJob",
    "PieceOutcome",
    "PlanSpec",
    "PolicySpec",
    "Projection",
    "Regimes",
    "RunResult",
    "RunnerError",
    "StudyOutcome",
    "StudyRunner",
    "Throughput",
    "arm_inputs",
    "check_default_pairing",
    "contiguous_blocks",
    "cost_class",
    "counterparty_model",
    "default_workers",
    "failed_block",
    "paired_market_models",
    "plan_chunks",
    "plan_complete",
    "plan_file",
    "plan_state_name",
    "policy_class",
    "project",
    "read_cell_rows",
    "read_plan_rows",
    "resolve_cell",
    "run_block",
    "run_ids",
    "run_many",
    "run_paired",
    "same_market_model",
    "status_counts",
    "status_of_exception",
    "stored_plan",
    "unavailable_row",
    "with_design_weights",
    "write_piece",
]

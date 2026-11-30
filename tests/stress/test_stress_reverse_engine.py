"""Engine-backed reverse-stress evaluation of the reference fund.

``ReferenceResolver`` resolves deterministic cells of the reference terms: the grid
configuration, the calibrated parameter file, the funding conditions of the cell's lattice
point and standby limit, the shock ramped linearly over its ramp from the onset day and
then held (``x_t = (L f, e) / r`` on each ramp day), and a fresh standard policy.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

from functools import cache

import numpy as np
import pytest
from stress_testing import LENDER, ROOT, lattice, reference_parameters

from marginbound.calibration.parameters import DistributionName, ParameterFile
from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.funding.regimes import FundingConditions
from marginbound.market.paths import (
    EQUITY_COLUMN,
    N_COMPONENTS,
    MarketModel,
    configured_market_model,
    market_states,
    paths_from_innovations,
)
from marginbound.market.state import MarketState
from marginbound.reporting.manifest import Envelope
from marginbound.simulation.engine import RunOptions
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.policy import Policy
from marginbound.simulation.standard import standard_policy
from marginbound.stress.cells import (
    DETERMINISTIC_PATH_ID,
    REFERENCE_CONFIGURATION,
    Cell,
    LatticePoint,
    MarketShock,
    PathRole,
    ReverseTarget,
)
from marginbound.stress.reverse import (
    FAILURE_RECORD_FIELDS,
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    EngineEvaluation,
    Outcome,
    PointOutcome,
    SerialEvaluator,
    reverse_search,
    search_geometry,
    shock_model,
    store_search,
)
from marginbound.stress.storage import ChunkSpan, StudyStore
from marginbound.stress.summary import obligation_class_of, party_of

N_NODES = 8


def same_outcome(first: PointOutcome, second: PointOutcome) -> bool:
    """Equal outcomes, NaN summary entries counting as equal."""
    if (first.fails, first.status) != (second.fails, second.status):
        return False
    if first.summary is None or second.summary is None:
        return first.summary is second.summary
    return all(
        (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        or a == b
        for a, b in zip(first.summary, second.summary, strict=True)
    )


@cache
def grid_configuration(identifier: str) -> FundConfig:
    return load_fund_config(ROOT / "config" / "grid" / f"{identifier}.json")


class ReferenceResolver:
    """Engine inputs of deterministic cells at the reference terms and sensitivity."""

    def configuration(self, cell: Cell) -> FundConfig:
        if cell.terms.term is not None or cell.sensitivity.name is not None:
            raise ValueError("reference terms and sensitivity only")
        return grid_configuration(cell.configuration)

    def parameters(self, cell: Cell) -> ParameterFile:
        return reference_parameters()

    def conditions(self, cell: Cell, configuration: FundConfig) -> FundingConditions:
        point = cell.funding
        if not isinstance(point, LatticePoint):
            raise ValueError("lattice points only")
        return FundingConditions.from_lattice(
            lattice(),
            configuration,
            overnight_rollover=point.overnight_rollover,
            repo_haircut=point.repo_haircut,
            uncommitted_availability=point.uncommitted_availability,
            term_renewal=point.term_renewal,
            ia_multiplier=point.ia_multiplier,
            standby_limit=cell.standby_limit,
            renewal_notice_days=configuration.repo.term_renewal_notice_days,
        )

    def market_model(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> MarketModel:
        if cell.covariance is None or cell.law not in ("student_t", "gaussian"):
            raise ValueError("stochastic cells only")
        law: DistributionName = "student_t" if cell.law == "student_t" else "gaussian"
        return configured_market_model(configuration, parameters, cell.covariance, law)

    def scenario_path(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> tuple[MarketState, ...]:
        shock = cell.shock
        if shock is None:
            raise ValueError("deterministic cells only")
        model = configured_market_model(configuration, parameters, "full")
        loadings = np.array(parameters.factors.loadings, dtype=np.float64)
        daily = np.zeros(N_COMPONENTS)
        daily[:N_NODES] = loadings @ np.array(shock.moves[:3]) / shock.ramp_days
        daily[EQUITY_COLUMN] = shock.moves[3] / shock.ramp_days
        x = np.zeros((1, model.n_days, N_COMPONENTS))
        first = shock.onset_day - 1
        x[0, first : first + shock.ramp_days] = daily
        paths = paths_from_innovations(model, np.array([DETERMINISTIC_PATH_ID]), x)
        return market_states(model, paths, 0)

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        return standard_policy(cell.policy, configuration, parameters=parameters)


def target(point: str, ramp: int = 5, standby: float = 5.0) -> ReverseTarget:
    return ReverseTarget(
        REFERENCE_CONFIGURATION, LatticePoint.named(lattice(), point), standby, "waterfall", ramp
    )


def test_flat_path_of_complete_withdrawal_fails_on_day_5() -> None:
    evaluation = EngineEvaluation(target("complete_withdrawal"), ReferenceResolver())
    result = evaluation((0.0, 0.0, 0.0, 0.0))
    assert result.fails
    summary = result.summary
    assert summary is not None and summary.path_id == DETERMINISTIC_PATH_ID
    assert summary.failure_day == 5
    assert obligation_class_of(summary.failure_class) is ObligationKind.OVERNIGHT_REPO
    assert party_of(summary.failure_counterparty) == LENDER
    # 16 plus interest against 10 of cash and 5 of standby: about 1.01 unmet.
    assert summary.unmet_amount == pytest.approx(1.01, abs=0.01)
    assert same_outcome(evaluation((0.0, 0.0, 0.0, 0.0)), result)


def test_severe_flat_path_and_a_large_equity_rise() -> None:
    # Without the standby facility the severe point fails on the flat path on day 5.
    without = EngineEvaluation(target("severe", ramp=1, standby=0.0), ReferenceResolver())
    flat = without((0.0, 0.0, 0.0, 0.0))
    assert flat.fails and flat.summary is not None and flat.summary.failure_day == 5
    assert flat.unmet_amount == pytest.approx(2.0, abs=0.02)
    # With it the waterfall sells on the notices and the flat path survives; a one-day
    # equity rise of 30% fails.
    evaluation = EngineEvaluation(target("severe", ramp=1), ReferenceResolver())
    assert not evaluation((0.0, 0.0, 0.0, 0.0)).fails
    rise = evaluation((0.0, 0.0, 0.0, 0.3))
    assert rise.fails
    assert rise.summary is not None
    assert rise.summary.failure_day >= 5


def test_stopping_at_the_first_failure_keeps_the_failure_record() -> None:
    cases = (
        (target("complete_withdrawal"), (0.0, 0.0, 0.0, 0.0)),
        (target("severe", ramp=1), (0.0, 0.0, 0.0, 0.3)),
    )
    for chosen, moves in cases:
        evaluation = EngineEvaluation(chosen, ReferenceResolver())
        assert evaluation.options == RunOptions(stop_at_failure=True)
        full = evaluation.full_run()
        assert full.options == RunOptions(stop_at_failure=False)
        stopped, complete = evaluation(moves), full(moves)
        assert stopped.fails and complete.fails
        assert stopped.summary is not None and complete.summary is not None
        for name in FAILURE_RECORD_FIELDS:
            assert getattr(stopped.summary, name) == getattr(complete.summary, name), name
    # A surviving path runs every day either way.
    survivor = EngineEvaluation(target("severe", ramp=1), ReferenceResolver())
    assert same_outcome(survivor((0.0, 0.0, 0.0, 0.0)), survivor.full_run()((0.0, 0.0, 0.0, 0.0)))


def test_search_of_a_flat_path_failure_is_stored_with_its_evidence(tmp_path: Path) -> None:
    chosen = target("complete_withdrawal")
    evaluation = EngineEvaluation(chosen, ReferenceResolver())
    full = evaluation.full_run()
    result = reverse_search(
        chosen,
        SerialEvaluator(evaluation),
        shock_model(reference_parameters()),
        geometry=search_geometry(256),
        replay_evaluator=SerialEvaluator(full),
    )
    assert result.outcome is Outcome.FLAT_PATH_FAILURE
    assert result.flat_path_failure and result.converged
    assert result.engine_runs == 2
    assert result.replays[0].fails and result.replays[0].identical
    # The stored evidence is the full run, not the evaluation stopped at the failure.
    replayed = result.replays[0].outcome
    assert isinstance(replayed, PointOutcome)
    assert same_outcome(replayed, full((0.0, 0.0, 0.0, 0.0)))
    assert replayed.summary is not None and math.isfinite(replayed.summary.nav_horizon)
    store = StudyStore(tmp_path)
    written = store_search(store, result, "")
    assert len(written) == 3
    record = store.read_record(
        REVERSE_RECORD_KIND, chosen.short_hash, schema_version=REVERSE_SCHEMA_VERSION
    )
    assert isinstance(record, Envelope)
    candidate = record.payload["candidate"]
    assert isinstance(candidate, dict)
    binding = candidate["binding"]
    assert isinstance(binding, dict)
    assert binding["obligation"] == "overnight_repo" and binding["day"] == 5
    flat = chosen.cell(MarketShock.flat())
    assert candidate["cell"] == flat.key
    chunk = store.read_chunk(flat, PathRole.FINAL, 0, ChunkSpan(0, 1))
    assert chunk.shape == (1,) and int(chunk["path_id"][0]) == DETERMINISTIC_PATH_ID
    assert int(chunk["failure_day"][0]) == 5
    assert replayed.summary is not None
    assert float(chunk["nav_horizon"][0]) == replayed.summary.nav_horizon
    # Storing again is idempotent.
    assert store_search(store, result, "") == written
    # A flat-path failure supplied by the caller is stored without any evaluation.
    supplied = reverse_search(
        chosen,
        SerialEvaluator(evaluation),
        shock_model(reference_parameters()),
        geometry=search_geometry(256),
        flat_path=replayed,
    )
    assert not supplied.searched and supplied.engine_runs == 0
    assert len(store_search(StudyStore(tmp_path / "supplied"), supplied, "")) == 3

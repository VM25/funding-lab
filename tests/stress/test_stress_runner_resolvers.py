"""Cell resolvers shared by the runner and targeted-sample tests; no tests of its own.

``ReferenceResolver`` gives the inputs of reference-fund cells under the shipped funding
regimes, any standby limit, both innovation laws and flat scenarios. ``FaultyResolver`` and
``CrashingResolver`` add policies that raise, or end their process, on some paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import os
from collections.abc import Sequence

import numpy as np
from stress_testing import lattice, reference_config, reference_parameters, regimes

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.funding.regimes import FundingConditions
from marginbound.market.paths import (
    MarketModel,
    configured_market_model,
    market_states,
    paths_from_innovations,
)
from marginbound.market.state import MarketState
from marginbound.simulation.policy import Action, Observation, Policy
from marginbound.simulation.standard import scenario_conditions, standard_policy
from marginbound.stress.cells import DETERMINISTIC_PATH_ID, Cell, CellError, FundingRegimeRef


class ReferenceResolver:
    """Cell inputs of the reference fund with the shipped regimes and lattice: funding
    regimes, reference terms and model, flat scenarios."""

    def configuration(self, cell: Cell) -> FundConfig:
        if not cell.terms.is_reference:
            raise CellError("the test resolver knows the reference terms only")
        return reference_config()

    def parameters(self, cell: Cell) -> ParameterFile:
        if not cell.sensitivity.is_reference:
            raise CellError("the test resolver knows the reference model only")
        return reference_parameters()

    def conditions(self, cell: Cell, configuration: FundConfig) -> FundingConditions:
        if not isinstance(cell.funding, FundingRegimeRef):
            raise CellError("the test resolver knows the funding regimes only")
        return scenario_conditions(
            configuration,
            cell.funding.name,
            regimes=regimes(),
            lattice=lattice(),
            standby_limit=cell.standby_limit,
        )

    def market_model(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> MarketModel:
        if cell.covariance is None or cell.law not in ("student_t", "gaussian"):
            raise CellError("a stochastic cell names its covariance regime and law")
        if cell.law == "student_t":
            return configured_market_model(configuration, parameters, cell.covariance, "student_t")
        return configured_market_model(configuration, parameters, cell.covariance, "gaussian")

    def scenario_path(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> tuple[MarketState, ...]:
        if cell.shock is None or not cell.shock.is_flat:
            raise CellError("the test resolver knows the flat market only")
        model = configured_market_model(configuration, parameters, "full", "gaussian")
        flat = np.zeros((1, model.n_days, 9))
        paths = paths_from_innovations(model, np.array([DETERMINISTIC_PATH_ID]), flat)
        return market_states(model, paths, 0)

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        return standard_policy(cell.policy, configuration, parameters=parameters)


class FaultyPolicy:
    """A standard policy that raises on day 2 when the day-1 close of the equity index is
    above its opening level."""

    def __init__(self, inner: Policy, level: float) -> None:
        self.inner = inner
        self.level = level

    def decide(self, observation: Observation) -> Sequence[Action]:
        if observation.day == 2 and observation.prior_close.equity_index > self.level:
            raise RuntimeError("synthetic fault in the policy")
        return self.inner.decide(observation)


class FaultyResolver(ReferenceResolver):
    """The reference resolver with policies that raise on some paths."""

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        inner = super().policy(cell, configuration, parameters)
        return FaultyPolicy(inner, configuration.equity.index_level)


class CrashingPolicy(FaultyPolicy):
    """A standard policy whose process ends abruptly where ``FaultyPolicy`` raises."""

    def decide(self, observation: Observation) -> Sequence[Action]:
        if observation.day == 2 and observation.prior_close.equity_index > self.level:
            os._exit(3)
        return self.inner.decide(observation)


class CrashingResolver(ReferenceResolver):
    """The reference resolver whose buffer policy ends its process on some paths."""

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        inner = super().policy(cell, configuration, parameters)
        if cell.policy != "buffer":
            return inner
        return CrashingPolicy(inner, configuration.equity.index_level)


def study_files(root: Path) -> dict[str, bytes]:
    """Every deterministic file of a study's cells, by path below the cells directory:
    summaries, plans, samples, escalation decisions, precision and cell keys (timing,
    status and fault states are excluded)."""
    base = root / "data" / "local" / "study" / "cells"
    kept = (".npy",)
    names = ("cell.json", "precision.state.json")
    prefixes = ("plan.", "sample.", "escalation.")
    return {
        str(path.relative_to(base)): path.read_bytes()
        for path in sorted(base.rglob("*"))
        if path.is_file()
        and (path.suffix in kept or path.name in names or path.name.startswith(prefixes))
    }

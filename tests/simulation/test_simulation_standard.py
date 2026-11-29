"""Standard assembly of the event engine: the components of a funding scenario, their order
and handlers, the standard policies by name, and the errors of the assembly."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping

import pytest
from integration_testing import (
    conditions,
    flat,
    funding_lattice,
    funding_regimes,
    open_plain_funding,
    plain_config,
    reference_config,
)

from marginbound.funding.actions import (
    ACTION_COMPONENTS,
    ACTION_KINDS,
    COMPONENT_NAMES,
    INDEPENDENT_AMOUNT,
)
from marginbound.funding.regimes import FundingConditionsError
from marginbound.policies import BorrowedBufferPolicy, BufferPolicy, NoSalesPolicy, WaterfallPolicy
from marginbound.simulation import (
    STANDARD_POLICIES,
    ActionError,
    ActionHandler,
    Component,
    InvalidInputError,
    ObligationForm,
    ObligationKind,
    PathStatus,
    check_handlers,
    run_standard,
    scenario_conditions,
    standard_components,
    standard_policy,
)


def test_components_in_the_standard_order() -> None:
    config = plain_config()
    components = standard_components(config, conditions("normal", config))
    assert tuple(c.name for c in components) == COMPONENT_NAMES
    assert COMPONENT_NAMES == (
        "funding_conditions",
        "variation_margin",
        "independent_amount",
        "standby",
        "repo",
        "sales",
    )


def test_every_handler_is_registered_once() -> None:
    config = plain_config()
    components = standard_components(config, conditions("severe", config))
    executors = {kind: c.name for c in components for kind in c.action_handlers()}
    assert set(executors) == set(ACTION_KINDS)
    assert executors == dict(ACTION_COMPONENTS)
    delivered = [kind for c in components for kind in c.securities_handlers()]
    securities = {kind for kind in ObligationKind if kind.form is ObligationForm.SECURITIES}
    assert sorted(delivered) == sorted(securities)


def test_fresh_components_for_every_call() -> None:
    config = plain_config()
    funding = conditions("normal", config)
    first = standard_components(config, funding)
    second = standard_components(config, funding)
    assert all(a is not b for a, b in zip(first, second, strict=True))


def test_missing_handler_is_refused() -> None:
    config = plain_config()
    components = standard_components(config, conditions("normal", config))
    with pytest.raises(InvalidInputError, match="sell"):
        check_handlers([c for c in components if c.name != "sales"])
    with pytest.raises(InvalidInputError, match="borrow, pledge_repo"):
        check_handlers([c for c in components if c.name != "repo"])
    with pytest.raises(InvalidInputError, match="independent_amount_delivery"):
        check_handlers(
            [*[c for c in components if c.name != "independent_amount"], _ActionsOnly(components)]
        )


class _ActionsOnly(Component):
    """Executes the independent-amount actions and delivers nothing."""

    def __init__(self, components: tuple[Component, ...]) -> None:
        super().__init__(INDEPENDENT_AMOUNT)
        source = next(c for c in components if c.name == INDEPENDENT_AMOUNT)
        self._handlers = dict(source.action_handlers())

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        return self._handlers


def test_conditions_of_another_configuration() -> None:
    funding = conditions("normal", reference_config())
    other = plain_config().model_copy(
        update={"time": plain_config().time.model_copy(update={"horizon_days": 20})}
    )
    with pytest.raises(FundingConditionsError):
        standard_components(other, funding)
    with pytest.raises(FundingConditionsError):
        standard_components(plain_config(), object())  # type: ignore[arg-type]


def test_run_with_conditions_of_another_configuration_is_invalid_input() -> None:
    opened = open_plain_funding()
    funding = conditions("normal", plain_config()).__class__.normal_conditions(
        plain_config().model_copy(
            update={"time": plain_config().time.model_copy(update={"horizon_days": 20})}
        )
    )
    record = run_standard(opened, flat(opened), funding, "waterfall")
    assert record.status is PathStatus.INVALID_INPUT
    assert record.error is not None and record.error.day == 1


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("no_sales", NoSalesPolicy),
        ("waterfall", WaterfallPolicy),
        ("buffer", BufferPolicy),
        ("borrowed_buffer", BorrowedBufferPolicy),
    ],
)
def test_standard_policies_by_name(name: str, cls: type) -> None:
    policy = standard_policy(name, plain_config())
    assert type(policy) is cls
    assert name in STANDARD_POLICIES


def test_unknown_policy_name() -> None:
    with pytest.raises(ActionError):
        standard_policy("never_sells", plain_config())
    opened = open_plain_funding()
    with pytest.raises(ActionError):
        run_standard(opened, flat(opened), conditions("normal", plain_config()), "never_sells")


def test_run_standard_needs_an_opened_institution() -> None:
    with pytest.raises(InvalidInputError):
        run_standard(object(), (), conditions("normal", plain_config()), "waterfall")  # type: ignore[arg-type]


def test_scenario_conditions_by_name() -> None:
    config = plain_config()
    regimes, lattice = funding_regimes(), funding_lattice()
    for name in ("normal", "tightened", "severe"):
        funding = scenario_conditions(config, name, regimes=regimes, lattice=lattice)
        assert funding.name == name
    withdrawal = scenario_conditions(
        config, "complete_withdrawal", regimes=regimes, lattice=lattice, standby_limit=0.0
    )
    assert withdrawal.overnight_rollover_on(withdrawal.onset_day) == 0.0
    assert withdrawal.standby_limit == 0.0
    with pytest.raises(FundingConditionsError):
        scenario_conditions(config, "panic", regimes=regimes, lattice=lattice)


@pytest.mark.parametrize(
    "first", ["marginbound.funding", "marginbound.margin", "marginbound.policies"]
)
def test_assembly_imports_after_any_contract_package(first: str) -> None:
    """The standard assembly is importable whichever contract package is imported first."""
    code = f"import {first}; from marginbound.simulation import standard_components; print('ok')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"

"""Timed event engine, obligation book, payment-and-failure rule, policy interface and path
records.

``run_path`` takes an opened institution, a market path, a policy and contract components
through the business days of the horizon in the timed event order. ``standard_components``
builds the contract components of the fund for one funding scenario, with the
dealer-default component when a default schedule is given, ``standard_policy`` the standard
decision policies by name, and ``run_standard`` runs a path with them. ``run_with_defaults``
runs a path with a default schedule and ``run_with_thresholds`` with the dealers' default
thresholds and cumulative intensities. Amounts are USD millions.

The standard assembly is imported on first use: the contract packages it assembles are
built on this package.
"""

from typing import TYPE_CHECKING, Any

from marginbound.simulation.components import (
    ActionHandler,
    Component,
    Journal,
    PendingChange,
    PendingChanges,
    PendingMark,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.engine import (
    ENGINE,
    GRACE_CLASSES,
    NETTED_CLASSES,
    CutoffReceipts,
    RunOptions,
    grace_periods,
    run_path,
)
from marginbound.simulation.errors import (
    ActionError,
    ComputationalError,
    ContextError,
    InvalidInputError,
    ObligationError,
    OptimiserError,
    PositionCheckError,
    SimulationError,
)
from marginbound.simulation.obligations import (
    SECURITIES_WINDOW_POSITIONS,
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    ObligationRecord,
    ObligationStatus,
    SettlementLeg,
    TransferLeg,
    WithinClassOrder,
    settlement_key,
)
from marginbound.simulation.plain import PlainValue, to_plain
from marginbound.simulation.policy import (
    Action,
    DecisionRequirement,
    HoldPolicy,
    Notice,
    Observation,
    Policy,
    ResourceClaim,
    TermValue,
    Validation,
    build_observation,
    check_term_value,
)
from marginbound.simulation.records import (
    ActionRecord,
    DailyRecord,
    ErrorRecord,
    EventRecord,
    FailureRecord,
    PathRecord,
    PathStatus,
    RecordSink,
)

if TYPE_CHECKING:
    from marginbound.simulation.standard import (
        DEFAULT_COMPONENT_INDEX,
        STANDARD_POLICIES,
        DefaultPathRun,
        check_handlers,
        default_schedule,
        run_standard,
        run_with_defaults,
        run_with_thresholds,
        scenario_conditions,
        standard_components,
        standard_policy,
    )

_STANDARD = frozenset(
    {
        "DEFAULT_COMPONENT_INDEX",
        "STANDARD_POLICIES",
        "DefaultPathRun",
        "check_handlers",
        "default_schedule",
        "run_standard",
        "run_with_defaults",
        "run_with_thresholds",
        "scenario_conditions",
        "standard_components",
        "standard_policy",
    }
)


def __getattr__(name: str) -> Any:
    """The names of the standard assembly, imported on first use."""
    if name in _STANDARD:
        from marginbound.simulation import standard

        return getattr(standard, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_COMPONENT_INDEX",
    "ENGINE",
    "GRACE_CLASSES",
    "NETTED_CLASSES",
    "SECURITIES_WINDOW_POSITIONS",
    "STANDARD_POLICIES",
    "Action",
    "ActionError",
    "ActionHandler",
    "ActionRecord",
    "Component",
    "ComputationalError",
    "ContextError",
    "CutoffReceipts",
    "DailyRecord",
    "DecisionRequirement",
    "DefaultPathRun",
    "ErrorRecord",
    "EventRecord",
    "FailureRecord",
    "HoldPolicy",
    "InvalidInputError",
    "Journal",
    "Notice",
    "Obligation",
    "ObligationBook",
    "ObligationError",
    "ObligationForm",
    "ObligationKind",
    "ObligationRecord",
    "ObligationStatus",
    "Observation",
    "OptimiserError",
    "PathRecord",
    "PathStatus",
    "PendingChange",
    "PendingChanges",
    "PendingMark",
    "PlainValue",
    "Policy",
    "PositionCheckError",
    "RecordSink",
    "ResourceClaim",
    "RunOptions",
    "SecuritiesHandler",
    "SettlementLeg",
    "SimulationError",
    "StepContext",
    "TermValue",
    "TransferLeg",
    "Validation",
    "WithinClassOrder",
    "build_observation",
    "check_handlers",
    "check_term_value",
    "default_schedule",
    "grace_periods",
    "run_path",
    "run_standard",
    "run_with_defaults",
    "run_with_thresholds",
    "scenario_conditions",
    "settlement_key",
    "standard_components",
    "standard_policy",
    "to_plain",
]

"""Timed event engine, obligation book, payment-and-failure rule, policy interface and path
records.

``run_path`` takes an opened institution, a market path, a policy and contract components
through the business days of the horizon in the timed event order. Amounts are USD
millions.
"""

from marginbound.simulation.components import (
    ActionHandler,
    Component,
    Journal,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.engine import ENGINE, RunOptions, run_path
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

__all__ = [
    "ENGINE",
    "SECURITIES_WINDOW_POSITIONS",
    "Action",
    "ActionError",
    "ActionHandler",
    "ActionRecord",
    "Component",
    "ComputationalError",
    "ContextError",
    "DailyRecord",
    "DecisionRequirement",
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
    "Validation",
    "WithinClassOrder",
    "build_observation",
    "check_term_value",
    "run_path",
    "settlement_key",
    "to_plain",
]

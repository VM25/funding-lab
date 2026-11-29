"""Typed errors that end a path with a non-financial status.

A liquidity failure is a financial outcome and is never raised. The errors below are raised
by the engine, a component, an action or securities handler, or a policy when a path cannot
be computed; the engine records the error and gives the path the matching status:

* ``InvalidInputError``: a configuration, market path or registration the engine cannot
  accept (status ``invalid_input``);
* ``OptimiserError``: a policy that fails, returns a malformed proposal, or returns no valid
  action set for a required decision (status ``optimiser_error``);
* ``ComputationalError``: any other failure to compute (status ``computational_error``).
"""

from __future__ import annotations


class SimulationError(Exception):
    """Base class of the typed errors that end a path with a non-financial status."""


class InvalidInputError(SimulationError):
    """Raised for an input the engine cannot accept."""


class OptimiserError(SimulationError):
    """Raised when a policy cannot produce a valid decision."""


class ComputationalError(SimulationError):
    """Raised for any other failure to compute a path."""


class ActionError(OptimiserError):
    """Raised when an action is malformed."""


class ObligationError(ComputationalError):
    """Raised when an obligation is malformed or the obligation book is used out of order."""


class ContextError(ComputationalError):
    """Raised when a component acts outside its position or settles after a failure."""


class PositionCheckError(ComputationalError):
    """Raised when an identity checked after a state-changing position does not hold.

    Attributes:
        failures: Names of the failing checks.
    """

    def __init__(self, message: str, failures: tuple[str, ...]) -> None:
        super().__init__(message)
        self.failures = failures

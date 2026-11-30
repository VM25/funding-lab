"""Default-contingent equity move: a declared scenario parameter of the counterparty
analysis.

On the day ``tau`` a dealer defaults, the equity log level receives an additional shift
``j = ln(1 + J)`` in the closing marks of ``tau`` and of every later day; each dealer's
default adds its own shift. ``J`` is 0 in the reference, with the sensitivity levels -5%
and -10%. It is a synthetic assumption: no calibration is claimed.

The shift never enters the market-distress index. Every dealer's distress index,
intensity, matched scale and default threshold are computed from the path without the
shift, so no default is caused by another default and the matched marginal survival
curves hold at every level of ``J``. The functions of this module act only on equity
levels that are revalued after the default schedule has been fixed.

* Exposure-only run: the close-out exposure of a hypothetical default at ``tau`` is
  evaluated with the netting set revalued at ``t_x`` with the equity index multiplied by
  ``1 + J`` and the collateral balance unchanged (``close_out_exposure`` with
  ``jump=J``). With a close-out period of one day the close-out value is fixed at
  ``tau - 1``, before the shift, for every ``tau >= 2``, so ``J`` has no effect there.
* Integrated run: ``shifted_market_states`` multiplies the equity index of the closes of
  ``tau`` and later by ``1 + J`` once per defaulted dealer before the path is run.

Every result computed with a non-zero move carries ``assumption_label(J)`` and is reported
beside the same result without the move (``MoveComparison``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from marginbound.counterparty.types import (
    DEFAULT_MOVES,
    HORIZON_DAYS,
    CloseOutExposure,
    CloseOutTiming,
    CounterpartyError,
    DefaultSchedule,
    FloatArray,
    IntArray,
    NettingSetPaths,
    close_out_exposure,
)
from marginbound.market.state import MarketState

REFERENCE_MOVE: Final = 0.0
"""``J`` of the reference: no default-contingent move."""


def _check_move(move: float) -> float:
    if isinstance(move, bool) or not isinstance(move, int | float | np.floating):
        raise CounterpartyError(f"a default-contingent move is a number, got {move!r}")
    value = float(move)
    if not (math.isfinite(value) and value > -1.0):
        raise CounterpartyError("a default-contingent move is finite and above -100%")
    return value


@dataclass(frozen=True, slots=True)
class DefaultContingentMove:
    """Relative equity move ``J`` at each dealer default, a declared scenario parameter.

    Attributes:
        move: ``J``, a decimal above -1; 0 in the reference.

    Raises:
        CounterpartyError: If ``J`` is not finite or not above -1.
    """

    move: float = REFERENCE_MOVE

    def __post_init__(self) -> None:
        object.__setattr__(self, "move", _check_move(self.move))

    @property
    def log_shift(self) -> float:
        """``j = ln(1 + J)``, the shift of the equity log level per default."""
        return math.log1p(self.move)

    @property
    def factor(self) -> float:
        """``1 + J``, the factor on the equity level per default."""
        return 1.0 + self.move

    @property
    def synthetic(self) -> bool:
        """True when the move is non-zero, so results depend on a synthetic assumption."""
        return self.move != 0.0

    @property
    def label(self) -> str | None:
        """Assumption label of results computed with this move; None at ``J = 0``."""
        return assumption_label(self.move)


MOVE_LEVELS: Final = tuple(DefaultContingentMove(level) for level in DEFAULT_MOVES)
"""The reference and the declared sensitivity levels of ``J``."""


def assumption_label(move: float) -> str | None:
    """Label carried by every result computed with a non-zero default-contingent move;
    None for ``J = 0``.

    Raises:
        CounterpartyError: If the move is invalid.
    """
    value = _check_move(move)
    if value == 0.0:
        return None
    direction = "falls" if value < 0.0 else "rises"
    return (
        f"Synthetic assumption, not calibrated: the equity index {direction} by a further "
        f"{abs(value):.1%} at the close of each dealer default day"
    )


def default_count_by_day(
    default_days: Mapping[str, IntArray] | Sequence[IntArray], n_days: int
) -> IntArray:
    """Number of dealers in default at the close of each day, shape (paths, n_days + 1).

    Args:
        default_days: Default day of each dealer by path (0 for no default), each of shape
            (paths,).
        n_days: Last day of the result.

    Raises:
        CounterpartyError: If the arrays disagree in shape or hold invalid days.
    """
    arrays = (
        list(default_days.values()) if isinstance(default_days, Mapping) else list(default_days)
    )
    if not arrays:
        raise CounterpartyError("at least one dealer's default days are needed")
    if isinstance(n_days, bool) or not isinstance(n_days, int) or n_days < 0:
        raise CounterpartyError("the last day is a non-negative integer")
    first = np.asarray(arrays[0])
    if first.ndim != 1:
        raise CounterpartyError("default days are one-dimensional by path")
    count = np.zeros((first.shape[0], n_days + 1), dtype=np.int64)
    columns = np.arange(n_days + 1, dtype=np.int64)
    for array in arrays:
        days = np.asarray(array)
        if days.shape != first.shape or days.dtype.kind not in "iu":
            raise CounterpartyError("default days are integer arrays of one shape")
        if np.any(days < 0) or np.any(days > HORIZON_DAYS):
            raise CounterpartyError(f"a default day is 0 (none) or in 1..{HORIZON_DAYS}")
        defaulted = days > 0
        count += (defaulted[:, None] & (columns[None, :] >= days[:, None])).astype(np.int64)
    return count


def equity_shift_factors(
    default_days: Mapping[str, IntArray] | Sequence[IntArray],
    n_days: int,
    move: float | DefaultContingentMove,
) -> FloatArray:
    """Factor on the equity level at the close of each day, ``(1 + J)`` to the number of
    dealers in default at that close, shape (paths, n_days + 1).

    Raises:
        CounterpartyError: If the inputs are invalid.
    """
    level = move if isinstance(move, DefaultContingentMove) else DefaultContingentMove(move)
    count = default_count_by_day(default_days, n_days)
    if not level.synthetic:
        return np.ones(count.shape)
    factors: FloatArray = np.power(level.factor, count.astype(np.float64))
    return factors


def shifted_equity_index(
    equity_index: FloatArray,
    default_days: Mapping[str, IntArray] | Sequence[IntArray],
    move: float | DefaultContingentMove,
) -> FloatArray:
    """Equity index of a block of paths with the default-contingent move applied in the
    closes of each default day and after, shape (paths, days + 1).

    Raises:
        CounterpartyError: If the shapes disagree or the inputs are invalid.
    """
    index = np.asarray(equity_index, dtype=np.float64)
    if index.ndim != 2:
        raise CounterpartyError("the equity index has shape (paths, days + 1)")
    factors = equity_shift_factors(default_days, int(index.shape[1]) - 1, move)
    if factors.shape != index.shape:
        raise CounterpartyError("default days and the equity index disagree in paths")
    shifted: FloatArray = index * factors
    return shifted


def shifted_market_states(
    states: Sequence[MarketState],
    schedule: DefaultSchedule,
    move: float | DefaultContingentMove,
) -> tuple[MarketState, ...]:
    """Market states of one path for the integrated run, with the equity index of the
    closes of each default day and after multiplied by ``1 + J`` once per defaulted
    dealer. Rates, dates and overnight rates are unchanged, and so is every close before
    the first default.

    The default schedule must have been sampled from the path without the shift.

    Raises:
        CounterpartyError: If the states are not consecutive days from day 0 or the move
            is invalid.
    """
    level = move if isinstance(move, DefaultContingentMove) else DefaultContingentMove(move)
    path = tuple(states)
    if not path or any(state.day != day for day, state in enumerate(path)):
        raise CounterpartyError("market states run over consecutive days from day 0")
    if not level.synthetic or not schedule.any_default:
        return path
    shifted: list[MarketState] = []
    for state in path:
        defaults = len(schedule.defaulted_by(state.day))
        if defaults == 0:
            shifted.append(state)
            continue
        factor = level.factor ** float(defaults)
        shifted.append(dataclasses.replace(state, equity_index=state.equity_index * factor))
    return tuple(shifted)


@dataclass(frozen=True, slots=True)
class MoveComparison[T]:
    """A result computed with a non-zero default-contingent move, reported beside the same
    result without it.

    Attributes:
        move: ``J`` of the shifted result.
        reference: The result at ``J = 0``.
        shifted: The result at ``J``.
    """

    move: float
    reference: T
    shifted: T

    def __post_init__(self) -> None:
        object.__setattr__(self, "move", _check_move(self.move))

    @property
    def label(self) -> str | None:
        """Assumption label of the shifted result; None at ``J = 0``."""
        return assumption_label(self.move)


def compare_move[T](evaluate: Callable[[float], T], move: float) -> MoveComparison[T]:
    """Evaluate a result at ``J = 0`` and at ``J`` and pair them.

    Raises:
        CounterpartyError: If the move is invalid.
    """
    value = _check_move(move)
    return MoveComparison(value, evaluate(REFERENCE_MOVE), evaluate(value))


def close_out_exposure_with_move(
    paths: NettingSetPaths,
    timing: CloseOutTiming,
    move: float,
    horizon: int = HORIZON_DAYS,
) -> MoveComparison[CloseOutExposure]:
    """Close-out exposure of a netting set at ``J = 0`` and with the move ``J``, on the
    same paths and collateral balances.

    Raises:
        CounterpartyError: If the inputs are invalid.
    """
    return compare_move(lambda level: close_out_exposure(paths, timing, horizon, level), move)

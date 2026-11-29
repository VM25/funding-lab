"""Truncated chi-square mixing of the multivariate Student-t innovations.

Innovations are generated as ``x = A G / sqrt(W / nu)`` with ``G`` a standard normal
vector, ``W`` chi-square with ``nu`` degrees of freedom shared by every component and
truncated below at its ``q`` quantile ``w_q``, and ``A A' = Omega / k``. With
``V = nu / W``,

``k = E[V | W >= w_q] = nu / (nu - 2) * S_{nu-2}(w_q) / S_nu(w_q)``,

where ``S_m`` is the chi-square survival function with ``m`` degrees of freedom, so the
covariance of ``x`` is exactly ``Omega``. The identity follows from
``f_nu(w) / w = f_{nu-2}(w) / (nu - 2)`` for the chi-square density ``f``. Truncation
bounds ``V`` by ``nu / w_q``, so every moment of ``x`` and of ``exp`` of any component
is finite; a share ``q`` of untruncated draws lies below ``w_q``.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import integrate, stats

from marginbound.calibration.factors import FloatArray

TRUNCATION_QUANTILE: Final = 1e-7
"""Default lower truncation quantile of the mixing variable."""
_MAX_REDRAWS: Final = 64


class MixingError(ValueError):
    """Raised when the mixing parameters or inputs are invalid."""


@dataclass(frozen=True, slots=True)
class TruncatedMixing:
    """Truncated chi-square mixing variable.

    Attributes:
        nu: Degrees of freedom, above 2.
        truncation_quantile: Lower truncation quantile ``q`` of ``W``.
        truncation_point: ``w_q``, the ``q`` quantile of chi-square(``nu``).
        scale_adjustment: ``k = E[nu / W | W >= w_q]``; ``A A' = Omega / k``.
    """

    nu: float
    truncation_quantile: float
    truncation_point: float
    scale_adjustment: float


def truncated_mixing(nu: float, q: float = TRUNCATION_QUANTILE) -> TruncatedMixing:
    """Truncation point and scale adjustment of the mixing variable.

    Raises:
        MixingError: If ``nu <= 2`` or ``q`` is not in ``(0, 1)``.
    """
    if not np.isfinite(nu) or nu <= 2.0:
        raise MixingError(f"nu must be finite and exceed 2, got {nu}")
    if not 0.0 < q < 1.0:
        raise MixingError(f"truncation quantile must lie in (0, 1), got {q}")
    w_q = float(stats.chi2.ppf(q, nu))
    k = nu / (nu - 2.0) * float(stats.chi2.sf(w_q, nu - 2.0)) / float(stats.chi2.sf(w_q, nu))
    return TruncatedMixing(nu=nu, truncation_quantile=q, truncation_point=w_q, scale_adjustment=k)


def conditional_inverse_moment(nu: float, lower: float, power: int) -> float:
    """``E[(nu / W)^power | W >= lower]`` for ``W`` chi-square(``nu``), by quadrature.

    The integral is evaluated in ``u = ln w`` on ``[ln lower, inf)``.

    Raises:
        MixingError: If ``lower <= 0`` or ``power < 0``.
    """
    if lower <= 0.0 or power < 0:
        raise MixingError(f"need lower > 0 and power >= 0, got {lower}, {power}")

    def integrand(u: float) -> float:
        w = float(np.exp(u))
        return float((nu / w) ** power * stats.chi2.pdf(w, nu) * w)

    start = float(np.log(lower))
    mode = float(np.log(max(nu - 2.0 * power, 1.0)))
    pieces = sorted({start, max(start, mode), max(start, mode + 4.0)})
    total = 0.0
    for a, b in zip(pieces, [*pieces[1:], np.inf], strict=True):
        if b <= a:
            continue
        value, _ = integrate.quad(integrand, a, b, epsabs=0.0, epsrel=1e-12, limit=400)
        total += value
    return total / float(stats.chi2.sf(lower, nu))


def mixing_excess_kurtosis(mixing: TruncatedMixing, horizon: int = 1) -> float:
    """Excess kurtosis of an ``horizon``-day sum of i.i.d. days of any linear
    combination of ``x``: ``3 (E[V^2] / E[V]^2 - 1) / horizon`` with ``V = nu / W``
    conditional on ``W >= w_q``. Finite for every ``nu > 2``."""
    if horizon < 1:
        raise MixingError(f"horizon must be positive, got {horizon}")
    second = conditional_inverse_moment(mixing.nu, mixing.truncation_point, 2)
    return 3.0 * (second / mixing.scale_adjustment**2 - 1.0) / horizon


def draw_truncated_chi2(
    rng: np.random.Generator, nu: float, truncation_point: float, size: tuple[int, ...]
) -> FloatArray:
    """Chi-square(``nu``) draws conditioned on ``W >= truncation_point``.

    Draws below the truncation point are redrawn from the same generator, which gives
    the exact conditional law.

    Raises:
        MixingError: If redrawing does not terminate.
    """
    w: FloatArray = rng.chisquare(nu, size)
    for _ in range(_MAX_REDRAWS):
        low = w < truncation_point
        n_low = int(np.count_nonzero(low))
        if n_low == 0:
            return w
        w[low] = rng.chisquare(nu, n_low)
    raise MixingError("truncated chi-square draws did not terminate")


def mixing_factor(
    rng: np.random.Generator, mixing: TruncatedMixing, size: tuple[int, ...]
) -> FloatArray:
    """Multiplier ``sqrt(nu / (W k))`` applied to ``C G`` with ``C C' = Omega``."""
    w = draw_truncated_chi2(rng, mixing.nu, mixing.truncation_point, size)
    factor: FloatArray = np.sqrt(mixing.nu / (w * mixing.scale_adjustment))
    return factor

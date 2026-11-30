"""Market-distress index of the default intensity.

Driver. ``G_t = -(ln S_t - ln S_0 - carry and premium to t) = -sum_{s <= t} e_s`` is the
cumulative equity sell-off net of carry and premium, built only from the cumulative equity
innovation of the market paths. With ``F_t`` its distribution function under the model,

``Z_t = sqrt(t / H) Phi^{-1}(F_t(G_t))``, ``H = 30``, ``t = 1 .. 40``, ``Z_0 = 0``.

``Z_t`` is normal with variance ``t / H`` whatever the innovation law.

* Gaussian innovations: ``F_t(g) = Phi(g / (sigma sqrt(t)))`` with ``sigma`` the daily
  standard deviation of the equity innovation, so ``Z_t = G_t / (sigma sqrt(H))``, the
  standardised cumulative sell-off. It is evaluated in that form, which is exact and keeps
  full precision in the tails.
* Student-t innovations: ``F_t`` is tabulated per covariance regime from the dedicated
  distress-table stream, with plotting positions ``(rank - 0.5) / N``, linear
  interpolation between order statistics and clipping to the table's range; then
  ``Z_t`` is clipped to ``+-5.612 sqrt(t / H)``. The table keeps the order statistics at
  a fixed set of ranks: every rank in the extreme tails, then a spacing that grows in
  proportion to the distance from the nearer end of the sample, capped in the body. The
  largest difference between the stored table and the interpolant through every order
  statistic is measured at every sample point and reported with the table.

The model's distribution of the sell-off under the Student-t is evaluated independently by
Fourier inversion of the characteristic function of the sum of ``t`` scaled Student-t
innovations with the truncated mixing variable, and serves to measure the table's
Kolmogorov distance.

The index never includes a default-contingent shift of the equity level, so one dealer's
default never changes another dealer's intensity.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import special

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.types import (
    DISTRESS_HORIZON_DAYS,
    DISTRESS_INDEX_CLIP,
    DISTRESS_TABLE_PATHS,
    CounterpartyError,
    DistressIndex,
)
from marginbound.market.paths import EquityPaths, MarketModel, MarketPaths, simulate_equity
from marginbound.market.streams import DISTRESS_TABLE, ROOT_SEED, PathBlock

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

TABLE_SCHEMA_VERSION: Final = 1
"""Schema version of a stored distress table."""
TABLE_TAIL_SPACING: Final = 0.01
"""Rank spacing of the stored table as a fraction of the distance to the nearer end."""
TABLE_BODY_SPACING: Final = 2000
"""Largest rank spacing of the stored table."""
TABLE_CHUNK_PATHS: Final = 200_000
"""Paths generated at a time while tabulating."""
TABLE_DAYS_PER_PASS: Final = 20
"""Days sorted per generation pass while tabulating; bounds memory at
``N x days x 8`` bytes."""
FOURIER_POINTS: Final = 1 << 20
"""Size of the discrete sine transform of the Fourier inversion."""
FOURIER_STEP: Final = 0.004
"""Grid step of the inverted distribution, in standardised units per ``sqrt(t)``."""
FOURIER_FLOOR: Final = 1e-300
"""Characteristic-function terms below this value are dropped."""
DIAGNOSTIC_SLICE: Final = 1_000_000
"""Sample points evaluated at a time by the table diagnostics."""
QUADRATURE_NODES: Final = 64
"""Gauss-Legendre nodes of the truncation correction of the characteristic function."""


# Model distribution of the sell-off ----------------------------------------------------------


def _student_t_characteristic(
    u: FloatArray, nu: float, truncation_quantile: float, truncation_point: float
) -> FloatArray:
    """Characteristic function of ``T = g / sqrt(W / nu)`` with ``W`` chi-square(``nu``)
    conditioned on ``W >= w_q``, at ``u >= 0``.

    ``phi(u) = (phi_0(u) - I(u)) / (1 - q)`` with ``phi_0`` the Student-t characteristic
    function ``(sqrt(nu) u)^{nu/2} K_{nu/2}(sqrt(nu) u) / (Gamma(nu/2) 2^{nu/2 - 1})`` and
    ``I(u) = int_0^{w_q} f(w) exp(-u^2 nu / (2 w)) dw`` by Gauss-Legendre quadrature in
    ``s = (w / w_q)^{nu/2}``.
    """
    half = nu / 2.0
    z = math.sqrt(nu) * u
    phi0 = np.ones(u.shape)
    positive = z > 0.0
    zp = z[positive]
    with np.errstate(divide="ignore"):
        log_phi0 = (
            half * np.log(zp)
            + np.log(special.kve(half, zp))
            - zp
            - special.gammaln(half)
            - (half - 1.0) * math.log(2.0)
        )
    phi0[positive] = np.exp(log_phi0)
    if truncation_quantile == 0.0:
        return phi0
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_NODES)
    s = 0.5 * (nodes + 1.0)
    w = truncation_point * s ** (1.0 / half)
    constant = (
        (1.0 / half) * truncation_point**half / (2.0**half * math.exp(special.gammaln(half))) * 0.5
    )
    correction = np.zeros(u.shape)
    # Beyond this point exp(-u^2 nu / (2 w)) underflows for every w <= w_q.
    active = (u**2) * nu / (2.0 * truncation_point) < 800.0
    ua = u[active]
    exponent = -w[None, :] / 2.0 - (ua[:, None] ** 2) * nu / (2.0 * w[None, :])
    correction[active] = constant * (np.exp(exponent) @ weights)
    phi: FloatArray = np.maximum(phi0 - correction, 0.0) / (1.0 - truncation_quantile)
    return phi


@dataclass(frozen=True, slots=True)
class SellOffDistribution:
    """Distribution function ``F_t`` of the cumulative sell-off ``G_t`` under the model.

    ``G_t`` is the sum of ``t`` independent daily equity innovations with the sign
    reversed; the daily innovation is symmetric, so ``G_t`` has the law of the sum itself.

    Attributes:
        law: Innovation law.
        scale: Gaussian: the daily standard deviation of the equity innovation. Student-t:
            ``L_00``, the multiplier of ``g / sqrt(W / nu)``.
        nu: Degrees of freedom of the Student-t.
        truncation_quantile: ``q`` of the mixing variable.
        truncation_point: ``w_q`` of the mixing variable.
    """

    law: DistributionName
    scale: float
    nu: float
    truncation_quantile: float
    truncation_point: float
    _grids: dict[int, tuple[float, FloatArray, FloatArray]] = field(
        default_factory=dict, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.law not in ("gaussian", "student_t"):
            raise CounterpartyError(f"unknown innovation law {self.law!r}")
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise CounterpartyError("the sell-off scale is finite and positive")
        if self.law == "student_t" and not (math.isfinite(self.nu) and self.nu > 0.0):
            raise CounterpartyError("the degrees of freedom are finite and positive")
        if not 0.0 <= self.truncation_quantile < 1.0 or self.truncation_point < 0.0:
            raise CounterpartyError("the truncation of the mixing variable is invalid")

    @classmethod
    def from_model(cls, model: MarketModel) -> SellOffDistribution:
        """The sell-off distribution of a market model."""
        return cls(
            law=model.law,
            scale=float(model.factor[0, 0]),
            nu=float(model.nu),
            truncation_quantile=float(model.truncation_quantile),
            truncation_point=float(model.truncation_point),
        )

    def _grid(self, day: int) -> tuple[float, FloatArray, FloatArray]:
        """Step ``h``, ``F(j h) - 1/2`` and the density ``f(j h)`` for
        ``j = 0 .. FOURIER_POINTS / 4`` of the standardised sum ``sum_{i <= day} T_i``.

        Gil-Pelaez inversion, ``F(y) = 1/2 + (1/pi) int_0^inf sin(u y) phi(u)^t / u du``
        and ``f(y) = (1/pi) int_0^inf cos(u y) phi(u)^t du``, with the trapezoidal rule on
        ``u_k = k du``, ``du = 2 pi / (FOURIER_POINTS h)``, evaluated as discrete sine and
        cosine transforms. The rule's error is the mass of the distribution beyond
        three quarters of the period ``FOURIER_POINTS h``.
        """
        cached = self._grids.get(day)
        if cached is not None:
            return cached
        h = FOURIER_STEP * math.sqrt(day)
        du = 2.0 * math.pi / (FOURIER_POINTS * h)
        k = np.arange(FOURIER_POINTS // 2 + 1, dtype=np.float64)
        u = k * du
        phi = _student_t_characteristic(u, self.nu, self.truncation_quantile, self.truncation_point)
        with np.errstate(under="ignore"):
            power = np.where(phi > 0.0, phi, 0.0) ** day
        power[power < FOURIER_FLOOR] = 0.0
        sine_terms = np.zeros(FOURIER_POINTS)
        sine_terms[1 : k.size] = power[1:] / k[1:]
        cosine_terms = np.zeros(FOURIER_POINTS)
        cosine_terms[1 : k.size] = power[1:]
        quarter = FOURIER_POINTS // 4
        sine_sum = -np.fft.rfft(sine_terms).imag[: quarter + 1]
        cosine_sum = np.fft.rfft(cosine_terms).real[: quarter + 1]
        j = np.arange(quarter + 1, dtype=np.float64)
        centred: FloatArray = (du * j * h / 2.0 + sine_sum) / math.pi
        centred = np.maximum.accumulate(np.clip(centred, 0.0, 0.5))
        density: FloatArray = np.maximum(du * (0.5 + cosine_sum) / math.pi, 0.0)
        self._grids[day] = (h, centred, density)
        return h, centred, density

    def _standardised_half(self, day: int, y: FloatArray) -> FloatArray:
        """``F(y) - 1/2`` of the standardised sum at ``y >= 0`` by cubic Hermite
        interpolation of the grid values and densities; 1/2 beyond the grid."""
        h, centred, density = self._grid(day)
        last = centred.size - 1
        position = y / h
        index = np.minimum(np.floor(position), last - 1).astype(np.int64)
        s = position - index
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        value = (
            h00 * centred[index]
            + h10 * h * density[index]
            + h01 * centred[index + 1]
            + h11 * h * density[index + 1]
        )
        result: FloatArray = np.where(position >= last, 0.5, np.clip(value, 0.0, 0.5))
        return result

    def cdf(self, day: int, sell_off: FloatArray) -> FloatArray:
        """``F_day`` at the given values of ``G_day``.

        Raises:
            CounterpartyError: If the day is not positive.
        """
        if isinstance(day, bool) or not isinstance(day, int) or day < 1:
            raise CounterpartyError(f"a sell-off day is a positive integer, got {day!r}")
        g = np.asarray(sell_off, dtype=np.float64)
        if self.law == "gaussian":
            gaussian: FloatArray = special.ndtr(g / (self.scale * math.sqrt(day)))
            return gaussian
        half = self._standardised_half(day, np.abs(g) / self.scale)
        result: FloatArray = np.where(g >= 0.0, 0.5 + half, 0.5 - half)
        return result


# Tabulated distribution ---------------------------------------------------------------------


def table_ranks(
    n_paths: int,
    tail_spacing: float = TABLE_TAIL_SPACING,
    body_spacing: int = TABLE_BODY_SPACING,
) -> IntArray:
    """Ranks (1-based) of the order statistics kept in a table of ``n_paths`` values.

    The spacing at rank ``r`` is ``floor(tail_spacing * min(r, n + 1 - r))``, at least 1
    and at most ``body_spacing``; the set is symmetric and contains 1 and ``n``.

    Raises:
        CounterpartyError: If the sizes are invalid.
    """
    if isinstance(n_paths, bool) or not isinstance(n_paths, int) or n_paths < 2:
        raise CounterpartyError("a table needs at least two paths")
    if not (tail_spacing >= 0.0 and body_spacing >= 1):
        raise CounterpartyError("table spacings are non-negative and the body spacing >= 1")

    def spacing(rank: int) -> int:
        return min(max(int(tail_spacing * rank), 1), body_spacing)

    lower: list[int] = []
    rank = 1
    middle = (n_paths + 1) // 2
    while rank <= middle:
        lower.append(rank)
        rank += spacing(rank)
    last = lower[-1]
    if (n_paths + 1 - last) - last > spacing(last):
        # The two halves meet across the centre: keep the central rank and its mirror so
        # that no gap exceeds the spacing of the last lower rank.
        lower.append(middle)
    upper = [n_paths + 1 - r for r in lower]
    ranks = np.unique(np.array(lower + upper, dtype=np.int64))
    return ranks


@dataclass(frozen=True, slots=True)
class TableDay:
    """Diagnostics of one day of a distress table.

    Attributes:
        day: Grid day.
        sample_ks_distance: Kolmogorov distance of the empirical distribution of the
            ``N`` tabulated values from the model distribution.
        table_ks_distance: Largest difference between the stored table (with its clipping)
            and the model distribution, over the sample points and the ends.
        interpolation_error: Largest difference, at the sample points, between the stored
            table and the interpolant through every order statistic.
        smallest: Smallest tabulated value.
        largest: Largest tabulated value.
    """

    day: int
    sample_ks_distance: float
    table_ks_distance: float
    interpolation_error: float
    smallest: float
    largest: float

    def as_record(self) -> dict[str, float | int]:
        """Plain-data form."""
        return {
            "day": self.day,
            "sample_ks_distance": self.sample_ks_distance,
            "table_ks_distance": self.table_ks_distance,
            "interpolation_error": self.interpolation_error,
            "smallest": self.smallest,
            "largest": self.largest,
        }


@dataclass(frozen=True, slots=True)
class DistressTable:
    """Tabulated distribution function of the cumulative sell-off of one covariance regime
    under the Student-t.

    Attributes:
        law: Innovation law (``student_t``).
        regime: Covariance regime.
        n_paths: ``N``, paths tabulated.
        scale: ``L_00`` of the model tabulated; the table applies only to that model.
        nu: Degrees of freedom of the model tabulated.
        root_seed: Root seed of the distress-table stream.
        first_path_id: Global identifier of the first tabulated path.
        ranks: Ranks of the stored order statistics, 1-based, strictly increasing, from 1
            to ``N``, shape (knots,).
        values: Order statistics of ``G_t`` at those ranks, shape (days + 1, knots); row
            ``t`` is day ``t`` and row 0 is zero.
        days: Diagnostics of days 1 to the last day; empty when not measured.
    """

    law: DistributionName
    regime: str
    n_paths: int
    scale: float
    nu: float
    root_seed: int
    first_path_id: int
    ranks: IntArray
    values: FloatArray
    days: tuple[TableDay, ...] = ()

    def __post_init__(self) -> None:
        if self.law != "student_t":
            raise CounterpartyError("a distress table is tabulated under the Student-t")
        ranks = np.asarray(self.ranks)
        values = np.asarray(self.values)
        if ranks.ndim != 1 or ranks.size < 2 or ranks.dtype.kind not in "iu":
            raise CounterpartyError("table ranks are a one-dimensional integer array")
        if ranks[0] != 1 or ranks[-1] != self.n_paths or np.any(np.diff(ranks) <= 0):
            raise CounterpartyError("table ranks increase strictly from 1 to the path count")
        if values.ndim != 2 or values.shape[1] != ranks.size or values.shape[0] < 2:
            raise CounterpartyError("table values have shape (days + 1, knots)")
        if not np.all(np.isfinite(values)) or np.any(values[0] != 0.0):
            raise CounterpartyError("table values are finite with a zero day-0 row")
        if np.any(np.diff(values[1:], axis=1) < 0.0):
            raise CounterpartyError("table values are sorted on every day")
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise CounterpartyError("the table's model scale is finite and positive")

    @property
    def n_days(self) -> int:
        """Last tabulated day."""
        return int(np.asarray(self.values).shape[0]) - 1

    @property
    def probabilities(self) -> FloatArray:
        """Plotting positions ``(rank - 0.5) / N`` of the stored order statistics."""
        p: FloatArray = (np.asarray(self.ranks, dtype=np.float64) - 0.5) / self.n_paths
        return p

    @property
    def upper_probabilities(self) -> FloatArray:
        """``1 -`` the plotting positions, ``(N - rank + 0.5) / N``."""
        p: FloatArray = (self.n_paths - np.asarray(self.ranks, dtype=np.float64) + 0.5) / (
            self.n_paths
        )
        return p

    @property
    def ks_distance(self) -> float | None:
        """Largest Kolmogorov distance of the stored table from the model distribution
        across days; None when not measured."""
        if not self.days:
            return None
        return max(day.table_ks_distance for day in self.days)

    def check_day(self, day: int) -> None:
        """Raises CounterpartyError if the day is not tabulated."""
        if isinstance(day, bool) or not isinstance(day, int) or not 1 <= day <= self.n_days:
            raise CounterpartyError(f"day {day!r} is not in the table's days 1..{self.n_days}")

    def cdf(self, day: int, sell_off: FloatArray) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Tabulated ``F_day`` and ``1 - F_day`` at the given sell-offs, and the mask of
        values outside the table's range, where both are clipped to the end positions.

        Raises:
            CounterpartyError: If the day is not tabulated.
        """
        self.check_day(day)
        knots = np.asarray(self.values)[day]
        g = np.asarray(sell_off, dtype=np.float64)
        lower: FloatArray = np.interp(g, knots, self.probabilities)
        upper: FloatArray = np.interp(g, knots, self.upper_probabilities)
        outside: BoolArray = (g < knots[0]) | (g > knots[-1])
        return lower, upper, outside

    def matches(self, model: MarketModel) -> bool:
        """True when the table was tabulated for the model's regime, law and scale."""
        return (
            model.law == self.law
            and model.regime == self.regime
            and float(model.factor[0, 0]) == self.scale
            and float(model.nu) == self.nu
        )


def _day_diagnostics(
    day: int,
    sorted_values: FloatArray,
    knots: FloatArray,
    table: tuple[FloatArray, FloatArray],
    exact: SellOffDistribution,
) -> TableDay:
    """Kolmogorov distances of one day, evaluated in slices of ``DIAGNOSTIC_SLICE``
    sample points to bound memory."""
    n = sorted_values.size
    probabilities, upper = table
    sample_ks = 0.0
    table_ks = max(float(probabilities[0]), float(upper[-1]))
    interpolation = 0.0
    for first in range(0, n, DIAGNOSTIC_SLICE):
        values = sorted_values[first : first + DIAGNOSTIC_SLICE]
        rank = np.arange(first + 1, first + 1 + values.size, dtype=np.float64)
        model_cdf = exact.cdf(day, values)
        stored = np.interp(values, knots, probabilities)
        sample_ks = max(
            sample_ks,
            float(np.max(rank / n - model_cdf)),
            float(np.max(model_cdf - (rank - 1.0) / n)),
        )
        table_ks = max(table_ks, float(np.max(np.abs(stored - model_cdf))))
        interpolation = max(interpolation, float(np.max(np.abs(stored - (rank - 0.5) / n))))
    return TableDay(
        day=day,
        sample_ks_distance=sample_ks,
        table_ks_distance=table_ks,
        interpolation_error=interpolation,
        smallest=float(sorted_values[0]),
        largest=float(sorted_values[-1]),
    )


def tabulate_distress(
    model: MarketModel,
    n_paths: int = DISTRESS_TABLE_PATHS,
    *,
    root_seed: int = ROOT_SEED,
    chunk_paths: int = TABLE_CHUNK_PATHS,
    days_per_pass: int = TABLE_DAYS_PER_PASS,
    ranks: IntArray | None = None,
    diagnostics: bool = True,
) -> DistressTable:
    """Tabulate the distribution of the cumulative sell-off of a Student-t model on paths
    ``0 .. n_paths - 1`` of the distress-table stream, for every grid day.

    The values of each day are sorted in full and the order statistics at ``ranks`` (by
    default ``table_ranks(n_paths)``) are kept. The result depends neither on the chunk
    size nor on the days per pass.

    Raises:
        CounterpartyError: If the model is Gaussian or a size is invalid.
    """
    if model.law != "student_t":
        raise CounterpartyError("the sell-off is tabulated under the Student-t only")
    if isinstance(days_per_pass, bool) or not isinstance(days_per_pass, int) or days_per_pass < 1:
        raise CounterpartyError("days per pass is a positive integer")
    kept = table_ranks(n_paths) if ranks is None else np.asarray(ranks, dtype=np.int64)
    if kept.size < 2 or kept[0] != 1 or kept[-1] != n_paths or np.any(np.diff(kept) <= 0):
        raise CounterpartyError("table ranks increase strictly from 1 to the path count")
    n_days = model.n_days
    block = PathBlock(DISTRESS_TABLE, 0, n_paths)
    exact = SellOffDistribution.from_model(model) if diagnostics else None
    values = np.zeros((n_days + 1, kept.size))
    records: list[TableDay] = []
    probabilities = (kept.astype(np.float64) - 0.5) / n_paths
    upper = (n_paths - kept.astype(np.float64) + 0.5) / n_paths
    for first in range(1, n_days + 1, days_per_pass):
        last = min(first + days_per_pass - 1, n_days)
        sample = np.empty((last - first + 1, n_paths))
        for chunk in block.chunks(chunk_paths):
            equity = simulate_equity(model, chunk, last, root_seed=root_seed)
            offset = chunk.start - block.start
            sample[:, offset : offset + chunk.count] = -equity.equity_innovation_sum[
                :, first : last + 1
            ].T
        for index in range(sample.shape[0]):
            day = first + index
            row = sample[index]
            row.sort()
            values[day] = row[kept - 1]
            if exact is not None:
                records.append(
                    _day_diagnostics(day, row, values[day], (probabilities, upper), exact)
                )
        del sample
    return DistressTable(
        law="student_t",
        regime=model.regime,
        n_paths=n_paths,
        scale=float(model.factor[0, 0]),
        nu=float(model.nu),
        root_seed=root_seed,
        first_path_id=block.purpose.path_id(block.start),
        ranks=kept,
        values=values,
        days=tuple(records),
    )


# Storage ------------------------------------------------------------------------------------


def table_stem(regime: str) -> str:
    """File stem of the stored table of a regime."""
    return f"student_t-{regime}"


def write_distress_table(directory: Path, table: DistressTable) -> tuple[Path, Path, Path]:
    """Write a table as ``<stem>.json`` (metadata and diagnostics), ``<stem>.ranks.npy``
    and ``<stem>.values.npy`` in ``directory``; returns the three paths."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = table_stem(table.regime)
    meta = directory / f"{stem}.json"
    ranks = directory / f"{stem}.ranks.npy"
    values = directory / f"{stem}.values.npy"
    record = {
        "schema_version": TABLE_SCHEMA_VERSION,
        "law": table.law,
        "regime": table.regime,
        "n_paths": table.n_paths,
        "scale": table.scale,
        "nu": table.nu,
        "root_seed": table.root_seed,
        "first_path_id": table.first_path_id,
        "n_days": table.n_days,
        "n_knots": int(np.asarray(table.ranks).size),
        "plotting_position": "(rank - 0.5) / n_paths",
        "interpolation": "linear between stored order statistics, clipped to the range",
        "ks_distance": table.ks_distance,
        "days": [day.as_record() for day in table.days],
    }
    meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    np.save(ranks, np.asarray(table.ranks, dtype=np.int64), allow_pickle=False)
    np.save(values, np.asarray(table.values, dtype=np.float64), allow_pickle=False)
    return meta, ranks, values


def read_distress_table(directory: Path, regime: str) -> DistressTable:
    """Read the stored table of a regime.

    Raises:
        CounterpartyError: If the files are missing or inconsistent.
    """
    stem = table_stem(regime)
    meta_path = directory / f"{stem}.json"
    try:
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        ranks = np.load(directory / f"{stem}.ranks.npy", allow_pickle=False)
        values = np.load(directory / f"{stem}.values.npy", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise CounterpartyError(f"cannot read the distress table of {regime}: {exc}") from exc
    if record.get("schema_version") != TABLE_SCHEMA_VERSION or record.get("regime") != regime:
        raise CounterpartyError(f"the distress table of {regime} has an unexpected schema")
    return DistressTable(
        law=record["law"],
        regime=record["regime"],
        n_paths=int(record["n_paths"]),
        scale=float(record["scale"]),
        nu=float(record["nu"]),
        root_seed=int(record["root_seed"]),
        first_path_id=int(record["first_path_id"]),
        ranks=np.asarray(ranks, dtype=np.int64),
        values=np.asarray(values, dtype=np.float64),
        days=tuple(
            TableDay(
                day=int(item["day"]),
                sample_ks_distance=float(item["sample_ks_distance"]),
                table_ks_distance=float(item["table_ks_distance"]),
                interpolation_error=float(item["interpolation_error"]),
                smallest=float(item["smallest"]),
                largest=float(item["largest"]),
            )
            for item in record["days"]
        ),
    )


# Distress index -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClipCounts:
    """Clipping applied while computing a distress index, over days 1 to the last day.

    Attributes:
        values: Path-days computed.
        outside_table: Path-days whose sell-off lies outside the table's range.
        index_bound: Path-days at which the bound ``+-5.612 sqrt(t / H)`` binds.
        clipped: Path-days with either clipping.
    """

    values: int
    outside_table: int
    index_bound: int
    clipped: int

    @property
    def share(self) -> float:
        """Share of path-days clipped."""
        return self.clipped / self.values if self.values else 0.0


def sell_off(paths: MarketPaths | EquityPaths) -> FloatArray:
    """``G_t = -sum_{s <= t} e_s``, the cumulative equity sell-off net of carry and
    premium, shape (paths, days + 1); 0 at day 0."""
    g: FloatArray = -np.asarray(paths.equity_innovation_sum, dtype=np.float64)
    return g


def distress_values(
    g: FloatArray,
    model: MarketModel,
    table: DistressTable | None = None,
    *,
    horizon: int = DISTRESS_HORIZON_DAYS,
    clip: float = DISTRESS_INDEX_CLIP,
) -> tuple[FloatArray, ClipCounts]:
    """``Z_t`` from sell-offs ``G_t`` of shape (paths, days + 1) and the clipping applied.

    Raises:
        CounterpartyError: If the table is missing or does not belong to the model, or a
            day is not tabulated.
    """
    sell = np.asarray(g, dtype=np.float64)
    if sell.ndim != 2 or sell.shape[1] < 1:
        raise CounterpartyError("sell-offs have shape (paths, days + 1)")
    if not np.all(np.isfinite(sell)):
        raise CounterpartyError("sell-offs are finite")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise CounterpartyError("the index horizon is a positive integer")
    n_days = sell.shape[1] - 1
    z = np.zeros(sell.shape)
    total = sell.shape[0] * n_days
    if model.law == "gaussian":
        if table is not None:
            raise CounterpartyError("the Gaussian index is in closed form and takes no table")
        sigma = float(model.factor[0, 0])
        z[:, 1:] = sell[:, 1:] / (sigma * math.sqrt(horizon))
        return z, ClipCounts(total, 0, 0, 0)
    if table is None:
        raise CounterpartyError("the Student-t index needs the regime's distress table")
    if not table.matches(model):
        raise CounterpartyError("the distress table belongs to another model")
    if n_days > table.n_days:
        raise CounterpartyError(f"the table covers days 1..{table.n_days}, not {n_days}")
    outside = 0
    bound = 0
    clipped = 0
    for day in range(1, n_days + 1):
        lower, upper, beyond = table.cdf(day, sell[:, day])
        quantile = np.where(lower < 0.5, special.ndtri(lower), -special.ndtri(upper))
        root = math.sqrt(day / horizon)
        limit = clip * root
        raw = root * quantile
        binding = np.abs(raw) > limit
        z[:, day] = np.clip(raw, -limit, limit)
        outside += int(np.count_nonzero(beyond))
        bound += int(np.count_nonzero(binding))
        clipped += int(np.count_nonzero(beyond | binding))
    return z, ClipCounts(total, outside, bound, clipped)


def distress_index(
    paths: MarketPaths | EquityPaths,
    model: MarketModel,
    table: DistressTable | None = None,
    *,
    horizon: int = DISTRESS_HORIZON_DAYS,
    clip: float = DISTRESS_INDEX_CLIP,
) -> DistressIndex:
    """Market-distress index of a block of paths of ``model``.

    Built only from the cumulative equity innovation of the paths, never from the index
    level, so neither carry, premium nor any default-contingent move enters it.

    Raises:
        CounterpartyError: As ``distress_values``.
    """
    z, counts = distress_values(sell_off(paths), model, table, horizon=horizon, clip=clip)
    student = model.law == "student_t"
    return DistressIndex(
        law=model.law,
        regime=model.regime,
        path_ids=np.asarray(paths.path_ids, dtype=np.int64),
        values=z,
        table_ks_distance=table.ks_distance if (student and table is not None) else None,
        clipped_share=counts.share if student else None,
    )

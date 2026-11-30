"""Keyed random streams.

Every random number of a run comes from a counter-based Philox stream identified by a
root seed, a source and a purpose, read at the block of counters reserved for one path.

* The **source** names what is drawn: the equity part of the market innovations (one
  normal and one uniform for the mixing variable per day), the rate part (eight normals
  per day), or the unit-exponential default threshold of one dealer.
* The **purpose** names the set of paths: production paths, pilot paths, the
  intensity-verification set, the distress-index table and each of the intensity
  calibration sets. Each purpose owns a disjoint range of global path identifiers, so no
  path of one purpose is a path of another, and each purpose has its own key.
* Path ``n`` of a purpose reads the counter block starting at ``n`` times the block size
  of the source. The block size is fixed by the source and the reserved number of days,
  never by the number of paths or days requested, so a path's numbers are the same for
  any path count, starting path, chunking, worker count or order of evaluation.

Uniforms are the top 52 bits ``k`` of each 64-bit word, centred in their cell:
``(k + 0.5) / 2**52``. Every value is exact in double precision and lies in
``[2**-53, 1 - 2**-53]``, strictly inside (0, 1), and the grid is symmetric under
``u -> 1 - u``. With 53 bits the centre of a cell in [0.5, 1) is not representable and the
top cell rounds to 1.0. A unit-exponential threshold is ``-ln U`` of the first word of the
path's threshold block.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
WordArray = npt.NDArray[np.uint64]

ROOT_SEED: Final = 20251231
"""Root seed of the principal runs: the as-of date."""
STREAM_DAYS: Final = 64
"""Business days reserved per path in the market sources; a path may use any prefix."""
PATH_SET_CAPACITY: Final = 1 << 40
"""Paths available to each purpose; the width of its range of global path identifiers."""
CALIBRATION_SET_COUNT: Final = 10
"""Independent intensity calibration sets."""
WORDS_PER_COUNTER: Final = 4
"""Philox4x64 returns four 64-bit words per counter increment."""
EQUITY_WORDS_PER_DAY: Final = 2
"""Equity source: the equity normal, then the mixing-variable uniform."""
RATE_WORDS_PER_DAY: Final = 8
"""Rate source: one normal per zero-rate node."""
THRESHOLD_WORDS: Final = WORDS_PER_COUNTER
"""Threshold source: one counter per path; its first word is used."""
UNIFORM_BITS: Final = 52
"""Bits of each word used for a uniform; the cell centres are exact in double precision."""
_UNIFORM_SHIFT: Final = np.uint64(64 - UNIFORM_BITS)
_UNIFORM_SCALE: Final = 2.0**-UNIFORM_BITS
_KEY_PREFIX: Final = "marginbound"


class StreamError(ValueError):
    """Raised for an invalid stream, purpose or block of paths."""


class Source(StrEnum):
    """What a stream draws."""

    MARKET_EQUITY = "market.equity"
    """Per day: the normal driving the equity innovation, then the mixing uniform."""
    MARKET_RATES = "market.rates"
    """Per day: the normals driving the eight zero-rate node changes."""
    THRESHOLD = "threshold"
    """One unit-exponential default threshold per dealer and path."""

    @property
    def words_per_path(self) -> int:
        """Words reserved per path, a whole number of counters."""
        return _WORDS_PER_PATH[self]


_WORDS_PER_PATH: Final[dict[Source, int]] = {
    Source.MARKET_EQUITY: EQUITY_WORDS_PER_DAY * STREAM_DAYS,
    Source.MARKET_RATES: RATE_WORDS_PER_DAY * STREAM_DAYS,
    Source.THRESHOLD: THRESHOLD_WORDS,
}


class PathSet(StrEnum):
    """Sets of paths with disjoint identifiers."""

    PRODUCTION = "production"
    """Paths of the reported estimates."""
    PILOT = "pilot"
    """Paths of the pilot runs that set sample sizes; never reused for an estimate."""
    VERIFICATION = "intensity_verification"
    """Out-of-sample verification set of the matched survival curves."""
    DISTRESS_TABLE = "distress_table"
    """Tabulation of the distribution of the cumulative equity sell-off."""
    CALIBRATION = "intensity_calibration"
    """Intensity calibration sets, indexed 0 to ``CALIBRATION_SET_COUNT - 1``."""


_SLOTS: Final[dict[PathSet, int]] = {
    PathSet.PRODUCTION: 0,
    PathSet.PILOT: 1,
    PathSet.VERIFICATION: 2,
    PathSet.DISTRESS_TABLE: 3,
    PathSet.CALIBRATION: 4,
}


@dataclass(frozen=True, slots=True)
class Purpose:
    """A set of paths with its own stream key and range of global path identifiers.

    Attributes:
        path_set: The set.
        index: Calibration set number for ``PathSet.CALIBRATION``; 0 otherwise.

    Raises:
        StreamError: If the index is out of range for the set.
    """

    path_set: PathSet
    index: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path_set, PathSet):
            raise StreamError(f"path set must be a PathSet, got {self.path_set!r}")
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise StreamError(f"set index must be an integer, got {self.index!r}")
        limit = CALIBRATION_SET_COUNT if self.path_set is PathSet.CALIBRATION else 1
        if not 0 <= self.index < limit:
            raise StreamError(
                f"{self.path_set}: set index must be in [0, {limit}), got {self.index}"
            )

    @property
    def label(self) -> str:
        """Stable label of the purpose, part of its stream key."""
        if self.path_set is PathSet.CALIBRATION:
            return f"{self.path_set}.{self.index}"
        return str(self.path_set)

    @property
    def slot(self) -> int:
        """Position of the purpose's identifier range."""
        return _SLOTS[self.path_set] + self.index

    @property
    def first_path_id(self) -> int:
        """Global identifier of the purpose's path 0."""
        return self.slot * PATH_SET_CAPACITY

    def path_id(self, local: int) -> int:
        """Global identifier of the purpose's path ``local``.

        Raises:
            StreamError: If ``local`` is outside the purpose's capacity.
        """
        _check_local(local, 1)
        return self.first_path_id + local


PRODUCTION: Final = Purpose(PathSet.PRODUCTION)
PILOT: Final = Purpose(PathSet.PILOT)
VERIFICATION: Final = Purpose(PathSet.VERIFICATION)
DISTRESS_TABLE: Final = Purpose(PathSet.DISTRESS_TABLE)


def calibration_set(index: int) -> Purpose:
    """The intensity calibration set ``index``, 0 to ``CALIBRATION_SET_COUNT - 1``."""
    return Purpose(PathSet.CALIBRATION, index)


CALIBRATION_SETS: Final = tuple(calibration_set(k) for k in range(CALIBRATION_SET_COUNT))
PURPOSES: Final = (PRODUCTION, PILOT, VERIFICATION, DISTRESS_TABLE, *CALIBRATION_SETS)
"""Every purpose, in slot order."""


def purpose_of(path_id: int) -> tuple[Purpose, int]:
    """The purpose a global path identifier belongs to and its local index.

    Raises:
        StreamError: If no purpose owns the identifier.
    """
    if isinstance(path_id, bool) or not isinstance(path_id, int | np.integer) or path_id < 0:
        raise StreamError(f"a path identifier is a non-negative integer, got {path_id!r}")
    slot, local = divmod(int(path_id), PATH_SET_CAPACITY)
    for purpose in PURPOSES:
        if purpose.slot == slot:
            return purpose, local
    raise StreamError(f"path identifier {path_id} belongs to no purpose")


def _check_local(start: int, count: int) -> None:
    for name, value in (("start", start), ("count", count)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise StreamError(f"{name} must be an integer, got {value!r}")
    if start < 0 or count < 1 or start + count > PATH_SET_CAPACITY:
        raise StreamError(
            f"paths {start}..{start + count - 1} are outside a purpose's range "
            f"[0, {PATH_SET_CAPACITY})"
        )


@dataclass(frozen=True, slots=True)
class PathBlock:
    """Consecutive paths of one purpose.

    Attributes:
        purpose: Purpose of the paths.
        start: Local index of the first path.
        count: Number of paths.

    Raises:
        StreamError: If the block leaves the purpose's range.
    """

    purpose: Purpose
    start: int
    count: int

    def __post_init__(self) -> None:
        if not isinstance(self.purpose, Purpose):
            raise StreamError(f"purpose must be a Purpose, got {self.purpose!r}")
        _check_local(self.start, self.count)

    @property
    def path_ids(self) -> IntArray:
        """Global identifiers of the paths, shape (count,)."""
        first = self.purpose.first_path_id + self.start
        return np.arange(first, first + self.count, dtype=np.int64)

    def chunks(self, size: int) -> Iterator[PathBlock]:
        """The block in consecutive sub-blocks of at most ``size`` paths.

        Raises:
            StreamError: If ``size`` is not positive.
        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise StreamError(f"chunk size must be a positive integer, got {size!r}")
        for offset in range(0, self.count, size):
            yield PathBlock(self.purpose, self.start + offset, min(size, self.count - offset))


def stream_key(root_seed: int, source: Source | str, purpose: Purpose) -> int:
    """128-bit Philox key of ``(root seed, source, purpose)``.

    The root seed fills the high 64 bits; the low 64 bits are the first eight bytes of the
    SHA-256 digest of the stream label.

    Raises:
        StreamError: If the root seed is not a 64-bit unsigned integer or the source is
            empty.
    """
    if isinstance(root_seed, bool) or not isinstance(root_seed, int):
        raise StreamError(f"root seed must be an integer, got {root_seed!r}")
    if not 0 <= root_seed < 1 << 64:
        raise StreamError(f"root seed must be a 64-bit unsigned integer, got {root_seed}")
    if not (isinstance(source, str) and source.strip()):
        raise StreamError("a stream names its source")
    if not isinstance(purpose, Purpose):
        raise StreamError(f"purpose must be a Purpose, got {purpose!r}")
    label = f"{_KEY_PREFIX}.{source}.{purpose.label}"
    low = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    return (root_seed << 64) | low


def threshold_source(dealer: str) -> str:
    """Source label of a dealer's default thresholds.

    Raises:
        StreamError: If the dealer identifier is empty.
    """
    if not (isinstance(dealer, str) and dealer.strip()):
        raise StreamError("a threshold stream names its dealer")
    return f"{Source.THRESHOLD}.{dealer}"


def raw_words(
    root_seed: int, source: Source | str, block: PathBlock, words_per_path: int, used: int
) -> WordArray:
    """The first ``used`` words of each path's block, shape (count, used).

    Args:
        root_seed: Root seed.
        source: Source label.
        block: Paths to draw.
        words_per_path: Words reserved per path, a multiple of the counter width.
        used: Words returned per path, at most ``words_per_path``.

    Raises:
        StreamError: If the sizes are inconsistent.
    """
    if words_per_path < 1 or words_per_path % WORDS_PER_COUNTER:
        raise StreamError("words per path must be a positive multiple of the counter width")
    if not 1 <= used <= words_per_path:
        raise StreamError(f"words used must be in [1, {words_per_path}], got {used}")
    generator = np.random.Philox(key=stream_key(root_seed, source, block.purpose))
    generator.advance(block.start * (words_per_path // WORDS_PER_COUNTER))
    words = np.asarray(generator.random_raw(block.count * words_per_path), dtype=np.uint64)
    return words.reshape(block.count, words_per_path)[:, :used]


def to_uniform(words: WordArray) -> FloatArray:
    """Uniforms in ``[2**-53, 1 - 2**-53]`` from the top 52 bits of each word, each the
    exact centre of its cell."""
    top = (words >> _UNIFORM_SHIFT).astype(np.float64)
    uniform: FloatArray = (top + 0.5) * _UNIFORM_SCALE
    return uniform


def market_uniforms(root_seed: int, source: Source, block: PathBlock, n_days: int) -> FloatArray:
    """Uniforms of a market source for days 1..``n_days``, shape (count, n_days, words per
    day); day ``t`` is at index ``t - 1``.

    Raises:
        StreamError: If the source is not a market source or ``n_days`` exceeds the
            reserved days.
    """
    per_day = {Source.MARKET_EQUITY: EQUITY_WORDS_PER_DAY, Source.MARKET_RATES: RATE_WORDS_PER_DAY}
    if source not in per_day:
        raise StreamError(f"{source} is not a market source")
    if isinstance(n_days, bool) or not isinstance(n_days, int) or not 1 <= n_days <= STREAM_DAYS:
        raise StreamError(f"days must be an integer in [1, {STREAM_DAYS}], got {n_days!r}")
    width = per_day[source]
    words = raw_words(root_seed, source, block, source.words_per_path, width * n_days)
    return to_uniform(words).reshape(block.count, n_days, width)


def default_thresholds(root_seed: int, dealer: str, block: PathBlock) -> FloatArray:
    """Unit-exponential default thresholds ``E = -ln U`` of a dealer, shape (count,).

    The threshold of a path depends only on the root seed, the dealer and the path's
    global identifier, so every sensitivity value, policy and run of the same path uses the
    same threshold.
    """
    words = raw_words(root_seed, threshold_source(dealer), block, THRESHOLD_WORDS, 1)
    thresholds: FloatArray = -np.log(to_uniform(words[:, 0]))
    return thresholds

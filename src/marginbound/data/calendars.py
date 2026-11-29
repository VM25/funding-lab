"""Rule-based US bond-market and equity-market holiday calendars.

The calendars used for the market data cover 2018-2026. An extended bond-market
calendar applies the same rules, special closures and open exceptions through 2036 for
contractual dates beyond the data window; after 2026 it contains rule holidays only.

Each calendar is generated from recurring holiday rules with weekend observance, plus
explicitly listed special closures and explicitly listed rule holidays on which the
market was open. Every listed date carries a short source note.

Observance conventions
----------------------
* Equity market (NYSE holiday rule): a holiday on a Sunday is observed on the following
  Monday; a holiday on a Saturday is observed on the preceding Friday, except New Year's
  Day, which is then not observed because the Friday ends a yearly accounting period.
* Bond market (SIFMA holiday recommendations): the same conventions for the holidays
  shared with the equity market; Columbus Day and Veterans Day are additional closures.
  Veterans Day on a Saturday is not observed; on a Sunday it is observed on Monday.
* Juneteenth National Independence Day is a closure in both markets from 2022.
"""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from types import MappingProxyType
from typing import Final

from marginbound.data.sources import DateWindow

CALENDAR_COVERAGE: Final = DateWindow(date(2018, 1, 1), date(2026, 12, 31))
"""Closed interval of dates on which the data calendars are defined."""

EXTENDED_COVERAGE: Final = DateWindow(date(2018, 1, 1), date(2036, 12, 31))
"""Closed interval of dates on which the extended bond-market calendar is defined."""

US_BOND_MARKET: Final = "us_bond_market"
US_EQUITY_MARKET: Final = "us_equity_market"

_MONDAY, _THURSDAY, _FRIDAY, _SATURDAY, _SUNDAY = 0, 3, 4, 5, 6
_JUNETEENTH_FIRST_YEAR: Final = 2022


class CalendarCoverageError(Exception):
    """Raised when a date outside a calendar's coverage is queried."""


@dataclass(frozen=True, slots=True)
class DatedNote:
    """A date with a short source note."""

    day: date
    note: str


@dataclass(frozen=True, slots=True)
class MarketCalendar:
    """Holiday calendar of one market over ``coverage``.

    Attributes:
        name: Calendar identifier.
        description: One-line description of the market and the rule source.
        coverage: Interval on which the calendar is defined.
        rules: Human-readable statement of each recurring rule and observance convention.
        holidays: Closure date to holiday name, for every closure in ``coverage``.
        special_closures: Closures that no recurring rule generates.
        open_exceptions: Rule-generated holidays on which the market was open; they are
            not in ``holidays``.
    """

    name: str
    description: str
    coverage: DateWindow
    rules: tuple[str, ...]
    holidays: Mapping[date, str] = field(repr=False)
    special_closures: tuple[DatedNote, ...]
    open_exceptions: tuple[DatedNote, ...]

    def _require_covered(self, day: date) -> None:
        if not self.coverage.contains(day):
            raise CalendarCoverageError(
                f"{self.name}: {day} outside {self.coverage.start}..{self.coverage.end}"
            )

    def is_closure(self, day: date) -> bool:
        """Return whether ``day`` is a listed weekday closure.

        Raises:
            CalendarCoverageError: If ``day`` is outside ``coverage``.
        """
        self._require_covered(day)
        return day in self.holidays

    def is_open(self, day: date) -> bool:
        """Return whether the market is open on ``day`` (a weekday that is not a closure).

        Raises:
            CalendarCoverageError: If ``day`` is outside ``coverage``.
        """
        return day.weekday() < _SATURDAY and not self.is_closure(day)

    def closures(self, window: DateWindow) -> tuple[date, ...]:
        """Return the closures in ``window``, ascending.

        Raises:
            CalendarCoverageError: If ``window`` is not inside ``coverage``.
        """
        self._require_covered(window.start)
        self._require_covered(window.end)
        return tuple(sorted(d for d in self.holidays if window.contains(d)))

    def closures_sha256(self) -> str:
        """Return the SHA-256 of the ISO closure dates in ``coverage``, one per line."""
        text = "".join(f"{d.isoformat()}\n" for d in sorted(self.holidays))
        return hashlib.sha256(text.encode("ascii")).hexdigest()


def easter_sunday(year: int) -> date:
    """Return the Gregorian Easter Sunday of ``year`` (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


def good_friday(year: int) -> date:
    """Return the Friday before Easter Sunday of ``year``."""
    return easter_sunday(year) - timedelta(days=2)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the ``n``-th (1-based) ``weekday`` (Monday = 0) of ``month``.

    Raises:
        ValueError: If ``n`` is not positive or the month has no such day.
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    first = date(year, month, 1)
    day = first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    if day.month != month:
        raise ValueError(f"{year}-{month:02d} has no weekday {weekday} number {n}")
    return day


def last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last ``weekday`` (Monday = 0) of ``month``."""
    nxt = date(year + month // 12, month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def observed_nearest(day: date) -> date:
    """Saturday to the preceding Friday, Sunday to the following Monday."""
    if day.weekday() == _SATURDAY:
        return day - timedelta(days=1)
    if day.weekday() == _SUNDAY:
        return day + timedelta(days=1)
    return day


def observed_sunday_only(day: date) -> date | None:
    """Sunday to the following Monday; a Saturday holiday is not observed."""
    if day.weekday() == _SATURDAY:
        return None
    if day.weekday() == _SUNDAY:
        return day + timedelta(days=1)
    return day


_Rule = tuple[str, Callable[[int], date | None]]


def _fixed(
    month: int, day: int, observe: Callable[[date], date | None]
) -> Callable[[int], date | None]:
    def rule(year: int) -> date | None:
        return observe(date(year, month, day))

    return rule


def _juneteenth(year: int) -> date | None:
    if year < _JUNETEENTH_FIRST_YEAR:
        return None
    return observed_nearest(date(year, 6, 19))


_SHARED_RULES: Final[tuple[_Rule, ...]] = (
    ("New Year's Day", _fixed(1, 1, observed_sunday_only)),
    ("Martin Luther King Jr. Day", lambda y: nth_weekday(y, 1, _MONDAY, 3)),
    ("Washington's Birthday", lambda y: nth_weekday(y, 2, _MONDAY, 3)),
    ("Good Friday", good_friday),
    ("Memorial Day", lambda y: last_weekday(y, 5, _MONDAY)),
    ("Juneteenth National Independence Day", _juneteenth),
    ("Independence Day", _fixed(7, 4, observed_nearest)),
    ("Labor Day", lambda y: nth_weekday(y, 9, _MONDAY, 1)),
    ("Thanksgiving Day", lambda y: nth_weekday(y, 11, _THURSDAY, 4)),
    ("Christmas Day", _fixed(12, 25, observed_nearest)),
)

_BOND_ONLY_RULES: Final[tuple[_Rule, ...]] = (
    ("Columbus Day", lambda y: nth_weekday(y, 10, _MONDAY, 2)),
    ("Veterans Day", _fixed(11, 11, observed_sunday_only)),
)

_SHARED_RULE_TEXT: Final = (
    "New Year's Day, January 1; Sunday observed Monday; Saturday not observed",
    "Martin Luther King Jr. Day, third Monday of January",
    "Washington's Birthday, third Monday of February",
    "Good Friday, two days before Gregorian Easter Sunday",
    "Memorial Day, last Monday of May",
    "Juneteenth National Independence Day, June 19, from 2022; "
    "Saturday observed Friday, Sunday observed Monday",
    "Independence Day, July 4; Saturday observed Friday, Sunday observed Monday",
    "Labor Day, first Monday of September",
    "Thanksgiving Day, fourth Thursday of November",
    "Christmas Day, December 25; Saturday observed Friday, Sunday observed Monday",
)

_BOND_RULE_TEXT: Final = (
    *_SHARED_RULE_TEXT,
    "Columbus Day, second Monday of October",
    "Veterans Day, November 11; Sunday observed Monday; Saturday not observed",
)

_MOURNING_2018: Final = "National day of mourning for President George H. W. Bush"
_MOURNING_2025: Final = "National day of mourning for President Jimmy Carter"

BOND_SPECIAL_CLOSURES: Final = (
    DatedNote(date(2018, 12, 5), f"{_MOURNING_2018}; SIFMA recommended a full close"),
)
"""Bond-market closures not generated by a recurring rule."""

BOND_OPEN_EXCEPTIONS: Final = (
    DatedNote(
        date(2021, 4, 2),
        "Good Friday; SIFMA recommended an early close (employment report released); "
        "Treasury yield series observed",
    ),
    DatedNote(
        date(2023, 4, 7),
        "Good Friday; SIFMA recommended an early close (employment report released); "
        "Treasury yield series observed",
    ),
    DatedNote(
        date(2026, 4, 3),
        "Good Friday; SIFMA 2026 holiday schedule recommends an early close at "
        "12:00 p.m. Eastern Time",
    ),
)
"""Good Fridays on which the bond market is open with an early close."""

EQUITY_SPECIAL_CLOSURES: Final = (
    DatedNote(date(2018, 12, 5), f"{_MOURNING_2018}; NYSE and Nasdaq closed"),
    DatedNote(date(2025, 1, 9), f"{_MOURNING_2025}; NYSE and Nasdaq closed"),
)
"""Equity-market closures not generated by a recurring rule."""


def _generate(
    rules: tuple[_Rule, ...],
    special: tuple[DatedNote, ...],
    open_exceptions: tuple[DatedNote, ...],
    coverage: DateWindow,
) -> dict[date, str]:
    holidays: dict[date, str] = {}
    for year in range(coverage.start.year, coverage.end.year + 1):
        for name, rule in rules:
            day = rule(year)
            if day is not None and coverage.contains(day):
                holidays[day] = name
    for item in open_exceptions:
        if item.day not in holidays:
            raise ValueError(f"open exception {item.day} is not a rule holiday")
        del holidays[item.day]
    for item in special:
        if item.day in holidays:
            raise ValueError(f"special closure {item.day} duplicates {holidays[item.day]}")
        holidays[item.day] = item.note
    weekend = [d for d in holidays if d.weekday() >= _SATURDAY]
    if weekend:
        raise ValueError(f"closures on weekends: {sorted(weekend)}")
    return dict(sorted(holidays.items()))


def build_calendar(
    name: str,
    description: str,
    rules: tuple[_Rule, ...],
    rule_text: tuple[str, ...],
    special: tuple[DatedNote, ...],
    open_exceptions: tuple[DatedNote, ...],
    coverage: DateWindow = CALENDAR_COVERAGE,
) -> MarketCalendar:
    """Generate a calendar from recurring rules, special closures and open exceptions.

    Raises:
        ValueError: If an open exception is not a rule holiday, a special closure
            duplicates a rule holiday, or a closure falls on a weekend.
    """
    return MarketCalendar(
        name=name,
        description=description,
        coverage=coverage,
        rules=rule_text,
        holidays=MappingProxyType(_generate(rules, special, open_exceptions, coverage)),
        special_closures=special,
        open_exceptions=open_exceptions,
    )


US_BOND_CALENDAR: Final = build_calendar(
    US_BOND_MARKET,
    "US Treasury cash market full-day closures, following SIFMA holiday recommendations",
    (*_SHARED_RULES, *_BOND_ONLY_RULES),
    _BOND_RULE_TEXT,
    BOND_SPECIAL_CLOSURES,
    BOND_OPEN_EXCEPTIONS,
)
"""US bond-market calendar over ``CALENDAR_COVERAGE``."""

US_BOND_CALENDAR_EXTENDED: Final = build_calendar(
    US_BOND_MARKET,
    "US Treasury cash market full-day closures, following SIFMA holiday recommendations; "
    "rule holidays only after 2026",
    (*_SHARED_RULES, *_BOND_ONLY_RULES),
    _BOND_RULE_TEXT,
    BOND_SPECIAL_CLOSURES,
    BOND_OPEN_EXCEPTIONS,
    EXTENDED_COVERAGE,
)
"""US bond-market calendar over ``EXTENDED_COVERAGE``; equal to ``US_BOND_CALENDAR`` on
``CALENDAR_COVERAGE``."""

US_EQUITY_CALENDAR: Final = build_calendar(
    US_EQUITY_MARKET,
    "US equity market (NYSE) full-day closures, following the NYSE holiday rule",
    _SHARED_RULES,
    _SHARED_RULE_TEXT,
    EQUITY_SPECIAL_CLOSURES,
    (),
)
"""US equity-market calendar over ``CALENDAR_COVERAGE``."""

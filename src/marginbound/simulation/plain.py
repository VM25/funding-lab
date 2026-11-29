"""Conversion of simulation values to plain data.

Plain data is built from strings, numbers, booleans, None, lists and string-keyed dicts.
Dates become ISO strings, enumerations their value (event positions their lower-case name),
accounts and locations their labels, moments a ``{"day", "position"}`` dict and dataclasses
a dict of their fields. A mapping key that is not a string is converted to plain data and
joined with ``|`` when it is a tuple.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Mapping
from enum import Enum

from marginbound.institution.accounts import Account
from marginbound.institution.inventory import Location
from marginbound.institution.positions import EventPosition, Moment

type PlainValue = str | int | float | bool | list[PlainValue] | dict[str, PlainValue] | None


def _key(key: object) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "|".join(_key(part) for part in key)
    value = to_plain(key)
    if isinstance(value, str):
        return value
    return repr(value)


def to_plain(value: object) -> PlainValue:
    """Plain-data form of a simulation value.

    Raises:
        TypeError: If the value has no plain-data form.
    """
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, EventPosition):
        return value.name.lower()
    if isinstance(value, Enum):
        return to_plain(value.value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else repr(value)
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, Account | Location):
        return value.label()
    if isinstance(value, Moment):
        return {"day": value.day, "position": value.position.name.lower()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_plain(getattr(value, field.name)) for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {_key(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, frozenset | set):
        return [to_plain(item) for item in sorted(value, key=_key)]
    if isinstance(value, tuple | list):
        return [to_plain(item) for item in value]
    raise TypeError(f"no plain-data form for {type(value).__name__}")

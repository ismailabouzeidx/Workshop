"""A canonical, JSON-ready description of a compiled mjlab task configuration.

Two configurations that describe the same task describe identically: functions by
their qualified names, dataclasses field by field, numbers rounded. Tests compare
task specs with the recipes they replace this way, and it shows what a spec built.
"""

import dataclasses
import enum
import functools
import math

from pydantic import BaseModel


def describe(value):
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float):
        return value if not math.isfinite(value) else round(value, 9)
    if isinstance(value, enum.Enum):
        return describe(value.value)
    if isinstance(value, functools.partial):
        return {
            "partial": describe(value.func),
            "args": [describe(arg) for arg in value.args],
            "kwargs": {key: describe(item) for key, item in sorted(value.keywords.items())},
        }
    if isinstance(value, BaseModel):
        return {"model": type(value).__name__, **describe(value.model_dump(mode="json"))}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "type": type(value).__name__,
            **{
                field.name: describe(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in sorted(value.items(), key=str)}
    if isinstance(value, list | tuple):
        return [describe(item) for item in value]
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    if callable(value):
        module = getattr(value, "__module__", "") or ""
        return f"{module}.{getattr(value, '__qualname__', type(value).__name__)}"
    return repr(value)

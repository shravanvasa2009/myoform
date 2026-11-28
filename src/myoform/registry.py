"""Typed, cached, strict access to the registries/*.yaml files (T0-1, D48).

Every model number lives in a registry; code reads it here instead of typing it. Unknown keys raise twice
over: at load (a misspelled field in a registry file) and at lookup (a misspelled name in code), so a typo
can never fall back to a default. Usage, as in docs/spec/17-code-style.md:

    from myoform import registry
    bcl = registry.parameters.protocol.s1_basic_cycle_length  # Parameter(value, unit, status, ...)
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import math
import re
import types
import typing
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

import yaml

REGISTRIES_DIR = Path(__file__).resolve().parents[2] / "registries"
# The five statuses defined in the header of registries/parameters.yaml.
Status = Literal["verified", "bible", "VERIFY", "design", "sweep"]
# String fields that describe a parameter group (e.g. coupling.law) rather than being parameters.
GROUP_NOTE_KEYS = frozenset({"decision", "law", "preparation", "finding", "source", "status", "use"})
PARAMETERS_SCHEMA_VERSION = 1
DECISION_ID = re.compile(r"D\d{2,}")
VALIDATION_ID = re.compile(r"V\d{2,}")


class RegistryError(ValueError):
    """A registry file breaks its schema: unknown key, missing field, wrong type or duplicate key."""


class UnknownKeyError(KeyError, AttributeError):
    """Code asked for a registry name that does not exist."""


@dataclasses.dataclass(frozen=True)
class Parameter:
    """One model parameter; `value` is None when the registry gives only a design range."""

    path: str
    unit: str
    status: Status
    value: Any = None
    range: tuple[float, float] | None = None
    source: str | None = None
    decision: str | None = None
    note: str | None = None
    validated_by: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ParameterGroup:
    """A top-level group of parameters.yaml (e.g. `protocol`) and its string notes."""

    name: str
    entries: Mapping[str, Parameter]
    notes: Mapping[str, str]

    def __getattr__(self, name: str) -> Parameter:
        return _lookup(self.entries, name, f"parameters.{self.name}")


@dataclasses.dataclass(frozen=True)
class Parameters:
    """registries/parameters.yaml: attribute access by group then name, or `get("group.name")`."""

    schema_version: int
    groups: Mapping[str, ParameterGroup]

    def __getattr__(self, name: str) -> ParameterGroup:
        return _lookup(self.groups, name, "parameters")

    def __iter__(self) -> Iterator[Parameter]:
        for group in self.groups.values():
            yield from group.entries.values()

    def get(self, path: str) -> Parameter:
        """Return the parameter at a dotted path such as `protocol.s1_count`."""
        group_name, _, name = path.partition(".")
        return getattr(getattr(self, group_name), name)


@dataclasses.dataclass(frozen=True)
class Registry:
    """Every registry file, validated; one field per registries/*.yaml stem."""

    parameters: Parameters


class _Dataclass(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Any]]


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys, which PyYAML would silently overwrite."""


def _unique_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        line = key_node.start_mark.line + 1
        # YAML 1.1 reads unquoted yes/no/on/off as booleans; every registry key is a name.
        if not isinstance(key, str):
            raise RegistryError(f"key {key!r} at line {line} is not a string; quote it")
        if key in mapping:
            raise RegistryError(f"duplicate key {key!r} at line {line}")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _read(path: Path) -> Any:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)
    except (RegistryError, yaml.YAMLError) as err:
        raise RegistryError(f"{path.name}: {err}") from err


def _lookup[V](table: Mapping[str, V], name: str, where: str) -> V:
    # Dunder probes (copy, pickle) must fail fast instead of reaching into a half-built instance.
    if name.startswith("_"):
        raise AttributeError(name)
    if name not in table:
        close = difflib.get_close_matches(name, list(table), n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise UnknownKeyError(f"unknown registry key {where}.{name}{hint}")
    return table[name]


def _shadows(cls: type, name: str) -> bool:
    return name in getattr(cls, "__dataclass_fields__", {}) or hasattr(cls, name)


def _check_name(cls: type, name: str, where: str) -> None:
    if not name.isidentifier() or name.startswith("_") or _shadows(cls, name):
        raise RegistryError(
            f"{where}: a name must be an identifier, without a leading underscore, and not an attribute "
            f"of {cls.__name__}"
        )


def _non_finite(node: Any) -> bool:
    if isinstance(node, float):
        return not math.isfinite(node)
    if isinstance(node, Mapping | tuple):
        return any(_non_finite(item) for item in (node.values() if isinstance(node, Mapping) else node))
    return False


def _freeze(node: Any) -> Any:
    if isinstance(node, dict):
        return types.MappingProxyType({key: _freeze(item) for key, item in node.items()})
    if isinstance(node, list):
        return tuple(_freeze(item) for item in node)
    return node


def _coerce(raw: Any, hint: Any, where: str) -> Any:
    """Check `raw` against a field's type hint and return it frozen (lists -> tuples, dicts -> mappings)."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint is Any:
        return _freeze(raw)
    if origin in (types.UnionType, typing.Union):
        if raw is None and type(None) in args:
            return None
        return _coerce(raw, next(arg for arg in args if arg is not type(None)), where)
    if origin is Literal:
        if raw not in args:
            raise RegistryError(f"{where}: {raw!r} is not one of {list(args)}")
        return raw
    if origin is tuple:
        if not isinstance(raw, list):
            raise RegistryError(f"{where}: expected a list, got {type(raw).__name__}")
        return tuple(_coerce(item, args[0], f"{where}[{i}]") for i, item in enumerate(raw))
    if hint is float and isinstance(raw, int) and not isinstance(raw, bool):
        return float(raw)
    if not isinstance(raw, hint) or (hint is not bool and isinstance(raw, bool)):
        raise RegistryError(f"{where}: expected {hint.__name__}, got {type(raw).__name__}")
    return raw


@functools.cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _build[T: _Dataclass](cls: type[T], raw: Any, where: str, **derived: Any) -> T:
    """Build a record from a registry mapping; unknown or missing keys raise RegistryError."""
    if not isinstance(raw, dict):
        raise RegistryError(f"{where}: expected a mapping, got {type(raw).__name__}")
    for key, expected in derived.items():
        if key in raw and raw[key] != expected:
            raise RegistryError(f"{where}: {key} {raw[key]!r} does not match {expected!r}")
    fields = {field.name: field for field in dataclasses.fields(cls)}
    merged = {**raw, **derived}
    unknown = sorted(set(merged) - set(fields))
    if unknown:
        raise RegistryError(f"{where}: unknown keys {unknown}")
    no_default = dataclasses.MISSING
    required = {
        name for name, f in fields.items() if f.default is no_default and f.default_factory is no_default
    }
    missing = sorted(required - set(merged))
    if missing:
        raise RegistryError(f"{where}: missing keys {missing}")
    hints = _hints(cls)
    return cls(**{key: _coerce(item, hints[key], f"{where}.{key}") for key, item in merged.items()})


def _parameter(raw: dict[str, Any], group_name: str, name: str) -> Parameter:
    where = f"parameters.{group_name}.{name}"
    param = _build(Parameter, raw, where, path=f"{group_name}.{name}")
    if not param.unit.strip():
        raise RegistryError(f"{where}: blank unit (write '-' for a dimensionless parameter)")
    if param.value is None and param.range is None:
        raise RegistryError(f"{where}: needs a value or a range")
    if _non_finite(param.value) or _non_finite(param.range):
        raise RegistryError(f"{where}: NaN or infinite number")
    if param.decision is not None and not DECISION_ID.fullmatch(param.decision):
        raise RegistryError(f"{where}: decision {param.decision!r} is not a decision ID (D12)")
    if not all(VALIDATION_ID.fullmatch(study) for study in param.validated_by):
        raise RegistryError(f"{where}: validated_by {list(param.validated_by)} must list study IDs (V15)")
    if param.range is not None:
        if len(param.range) != 2 or param.range[0] > param.range[1]:
            raise RegistryError(f"{where}: range must be [low, high], got {list(param.range)}")
        low, high = param.range
        nominal = param.value
        if nominal is not None and (isinstance(nominal, bool) or not isinstance(nominal, int | float)):
            raise RegistryError(f"{where}: a value next to a range must be a number, got {nominal!r}")
        if nominal is not None and not low <= nominal <= high:
            raise RegistryError(f"{where}: value {nominal} lies outside its range {[low, high]}")
    return param


def _parameters(raw: Any) -> Parameters:
    version = raw.get("schema_version") if isinstance(raw, dict) else None
    if type(version) is not int or version != PARAMETERS_SCHEMA_VERSION:
        raise RegistryError(f"parameters: this loader reads schema_version {PARAMETERS_SCHEMA_VERSION}")
    groups: dict[str, ParameterGroup] = {}
    for group_name, group_raw in raw.items():
        if group_name == "schema_version":
            continue
        _check_name(Parameters, group_name, f"parameters.{group_name}")
        if not isinstance(group_raw, dict):
            raise RegistryError(f"parameters.{group_name}: a group must be a mapping")
        entries: dict[str, Parameter] = {}
        notes: dict[str, str] = {}
        for name, entry in group_raw.items():
            where = f"parameters.{group_name}.{name}"
            _check_name(ParameterGroup, name, where)
            if isinstance(entry, dict):
                entries[name] = _parameter(entry, group_name, name)
            elif name in GROUP_NOTE_KEYS and isinstance(entry, str):
                if name == "status":
                    _coerce(entry, Status, where)
                if name == "decision" and not DECISION_ID.fullmatch(entry):
                    raise RegistryError(f"{where}: {entry!r} is not a decision ID (D12)")
                notes[name] = entry
            else:
                raise RegistryError(
                    f"{where}: unknown key (a parameter is a mapping with a unit and a status; group notes "
                    f"are strings named {sorted(GROUP_NOTE_KEYS)})"
                )
        groups[group_name] = ParameterGroup(
            group_name, types.MappingProxyType(entries), types.MappingProxyType(notes)
        )
    return Parameters(PARAMETERS_SCHEMA_VERSION, types.MappingProxyType(groups))


def load(registries_dir: Path = REGISTRIES_DIR) -> Registry:
    """Read and validate every registry file in `registries_dir`, once per process and directory."""
    return _load(registries_dir.resolve())


@functools.cache
def _load(registries_dir: Path) -> Registry:
    return Registry(parameters=_parameters(_read(registries_dir / "parameters.yaml")))


# Typed module attributes resolved on first use by __getattr__ (PEP 562): `registry.parameters` reads the
# repo's registries without an explicit load() call, and pyright still knows each attribute's type.
parameters: Parameters


def __getattr__(name: str) -> Any:
    if name in Registry.__dataclass_fields__:
        return getattr(load(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

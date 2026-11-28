"""Typed, cached, strict access to every registries/*.yaml file (T0-1, D48).

Every model number lives in a registry; code reads it here instead of typing it. Unknown keys raise twice
over: at load (a misspelled field in a registry file) and at lookup (a misspelled name in code), so a typo
can never fall back to a default. Usage, as in docs/spec/17-code-style.md:

    from myoform import registry
    bcl = registry.parameters.protocol.s1_basic_cycle_length  # Parameter(value, unit, status, ...)
"""

from __future__ import annotations

import dataclasses
import datetime as dt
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
GOALS_SCHEMA_VERSION = 1
# Closed value sets as they appear in the files; a new value is a deliberate loader change.
Tier = Literal["MUST", "SHOULD-EXPLORATORY", "STRETCH", "STRETCH-PRIORITY-1"]
ClaimStatus = Literal["supported", "pending"]
DecisionStatus = Literal["chosen", "bench"]
_EMPTY: Mapping[str, Any] = types.MappingProxyType({})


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
class Equation:
    """One entry of equations.yaml; code cites its ID next to the implementation."""

    id: str
    name: str
    latex: str
    used_in: tuple[str, ...]
    symbols: Mapping[str, str] = _EMPTY
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class Experiment:
    """One run specification of experiments.yaml (E01...)."""

    id: str
    title: str
    tier: Tier
    hypotheses: tuple[str, ...]
    dependent_variables: tuple[str, ...]
    analysis: str
    purpose: str | None = None
    independent_variable: str | None = None
    controls: str | None = None
    n: str | None = None
    procedure: str | None = None


@dataclasses.dataclass(frozen=True)
class Hypothesis:
    """A pre-registered hypothesis of criteria.yaml (H1...)."""

    id: str
    statement: str
    metric: str
    threshold: str
    experiments: tuple[str, ...]
    tier: Tier | None = None


@dataclasses.dataclass(frozen=True)
class Exploratory:
    """An exploratory endpoint of criteria.yaml (X1...), never promoted to a claim (D70, D72)."""

    id: str
    source: str
    statement: str
    predicted_direction: str


@dataclasses.dataclass(frozen=True)
class FollowUpReserve:
    """The production-budget share held for playbook follow-ups (D72)."""

    share_of_production_budget: float
    decided_by: str
    owner_signoff: bool

    def __post_init__(self) -> None:
        if not 0.0 <= self.share_of_production_budget <= 1.0:
            raise RegistryError(
                f"share_of_production_budget {self.share_of_production_budget} is not in [0, 1]"
            )


@dataclasses.dataclass(frozen=True)
class Criteria:
    """registries/criteria.yaml: hypotheses, validation acceptance (V01...), exploratory endpoints."""

    hypotheses: Mapping[str, Hypothesis]
    validation_acceptance: Mapping[str, str]
    exploratory: Mapping[str, Exploratory]
    follow_up_reserve: FollowUpReserve


@dataclasses.dataclass(frozen=True)
class Evidence:
    """Where a claim's support lives; at least one pointer is required."""

    citation: str | None = None
    literature_search: str | None = None
    results: str | None = None
    figure: str | None = None
    data: str | None = None
    record: str | None = None

    def __post_init__(self) -> None:
        if not any(getattr(self, field.name) for field in dataclasses.fields(self)):
            raise RegistryError("evidence names no pointer")


@dataclasses.dataclass(frozen=True)
class Claim:
    """A claim of claims.yaml with its evidence pointers."""

    id: str
    text: str
    evidence: Evidence
    status: ClaimStatus
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class Claims:
    """registries/claims.yaml: guarded words and the claims that may use them."""

    guarded_words: tuple[str, ...]
    claims: Mapping[str, Claim]


@dataclasses.dataclass(frozen=True)
class Milestone:
    """A dated milestone with its proof command."""

    id: str
    title: str
    due: dt.date
    track: str
    proof: str


@dataclasses.dataclass(frozen=True)
class KillSwitch:
    """A dated kill switch: if `condition` holds on `date`, `fallback` applies."""

    id: str
    date: dt.date
    condition: str
    fallback: str


@dataclasses.dataclass(frozen=True)
class Milestones:
    """registries/milestones.yaml."""

    code_freeze: dt.date
    garsef: str
    garsef_submission_deadline: str
    milestones: Mapping[str, Milestone]
    kill_switches: Mapping[str, KillSwitch]


@dataclasses.dataclass(frozen=True)
class Phase:
    """One phase of pipeline.yaml with its equations, libraries and decisions."""

    id: str
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    equations: tuple[str, ...]
    libraries: tuple[str, ...]
    decisions: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Goal:
    """A project goal and the IDs that satisfy it."""

    id: str
    statement: str
    satisfied_by: tuple[str, ...]
    hypotheses: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ForbiddenClaim:
    """A phrase pattern that may never appear in project text, and why."""

    pattern: str
    why: str

    def __post_init__(self) -> None:
        try:
            re.compile(self.pattern)
        except re.error as err:
            raise RegistryError(f"pattern {self.pattern!r} is not a valid regular expression: {err}") from err


@dataclasses.dataclass(frozen=True)
class Goals:
    """registries/goals.yaml."""

    schema_version: int
    goals: Mapping[str, Goal]
    external_inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    forbidden_claims: tuple[ForbiddenClaim, ...]


@dataclasses.dataclass(frozen=True)
class Scores:
    """An option's 1-5 scores on the six decision criteria (tools/registry/registry.py WEIGHTS)."""

    validity: int
    defensibility: int
    deadline: int
    cost: int
    ease: int
    precedent: int


@dataclasses.dataclass(frozen=True)
class Option:
    """One scored option of a decision."""

    name: str
    scores: Scores
    weighted: float


@dataclasses.dataclass(frozen=True)
class Decision:
    """One decision of decisions.yaml, exported from the D-file front matter."""

    id: str
    group: str
    title: str
    question: str
    status: DecisionStatus
    depends_on: tuple[str, ...]
    choice: str
    choice_option: str
    options: tuple[Option, ...]
    code: str
    file: str
    validated_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.choice_option not in {option.name for option in self.options}:
            raise RegistryError(f"choice_option {self.choice_option!r} names none of the options")


@dataclasses.dataclass(frozen=True)
class Registry:
    """Every registry file, validated; one field per registries/*.yaml stem."""

    parameters: Parameters
    equations: Mapping[str, Equation]
    experiments: Mapping[str, Experiment]
    criteria: Criteria
    claims: Claims
    milestones: Milestones
    pipeline: tuple[Phase, ...]
    goals: Goals
    decisions: Mapping[str, Decision]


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


def _is_record(hint: Any) -> bool:
    return isinstance(hint, type) and dataclasses.is_dataclass(hint)


def _coerce(raw: Any, hint: Any, where: str) -> Any:
    """Check `raw` against a field's type hint and return it frozen (lists -> tuples, dicts -> mappings)."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint is Any:
        return _freeze(raw)
    if _is_record(hint):
        return _build(hint, raw, where)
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
    if origin is Mapping:
        if not isinstance(raw, dict):
            raise RegistryError(f"{where}: expected a mapping, got {type(raw).__name__}")
        # Records keyed by their ID (EQ-MONO, E01, M1...) carry the key as their `id` field.
        keyed = _is_record(args[1]) and "id" in _hints(args[1])
        return types.MappingProxyType(
            {
                _coerce(key, args[0], f"{where} key"): _build(args[1], item, f"{where}.{key}", id=key)
                if keyed
                else _coerce(item, args[1], f"{where}.{key}")
                for key, item in raw.items()
            }
        )
    if hint is dt.date:
        if isinstance(raw, dt.date) and not isinstance(raw, dt.datetime):
            return raw
        if isinstance(raw, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            try:
                return dt.date.fromisoformat(raw)
            except ValueError as err:
                raise RegistryError(f"{where}: {raw!r} is not a calendar date") from err
        raise RegistryError(f"{where}: {raw!r} is not an ISO date (YYYY-MM-DD)")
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
    coerced = {key: _coerce(item, hints[key], f"{where}.{key}") for key, item in merged.items()}
    try:
        return cls(**coerced)
    except RegistryError as err:
        raise RegistryError(f"{where}: {err}") from err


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
    def read(stem: str) -> Any:
        return _read(registries_dir / f"{stem}.yaml")

    goals = _build(Goals, read("goals"), "goals")
    if goals.schema_version != GOALS_SCHEMA_VERSION:
        raise RegistryError(f"goals: this loader reads schema_version {GOALS_SCHEMA_VERSION}")
    pipeline = read("pipeline")
    if not isinstance(pipeline, dict) or set(pipeline) != {"phases"}:
        raise RegistryError("pipeline: expected exactly one key, phases")
    phases: tuple[Phase, ...] = _coerce(pipeline["phases"], tuple[Phase, ...], "pipeline.phases")
    phase_ids = [phase.id for phase in phases]
    if len(set(phase_ids)) != len(phase_ids):
        raise RegistryError(f"pipeline.phases: duplicate phase IDs in {phase_ids}")
    loaded = Registry(
        parameters=_parameters(read("parameters")),
        equations=_coerce(read("equations"), Mapping[str, Equation], "equations"),
        experiments=_coerce(read("experiments"), Mapping[str, Experiment], "experiments"),
        criteria=_build(Criteria, read("criteria"), "criteria"),
        claims=_build(Claims, read("claims"), "claims"),
        milestones=_build(Milestones, read("milestones"), "milestones"),
        pipeline=phases,
        goals=goals,
        decisions=_coerce(read("decisions"), Mapping[str, Decision], "decisions"),
    )
    _check_references(loaded)
    return loaded


def _check_references(loaded: Registry) -> None:
    """Every ID one registry cites must exist in the registry that defines it."""
    studies = set(loaded.criteria.validation_acceptance) | set(loaded.experiments)
    hypotheses, decisions = loaded.criteria.hypotheses, loaded.decisions
    group_decisions = (
        (f"parameters.{group.name}", (group.notes["decision"],))
        for group in loaded.parameters.groups.values()
        if "decision" in group.notes
    )
    cited: list[tuple[str, tuple[str, ...], Mapping[str, Any] | set[str]]] = [
        *(
            (f"parameters.{p.path}", (p.decision,) if p.decision else (), decisions)
            for p in loaded.parameters
        ),
        *((where, ids, decisions) for where, ids in group_decisions),
        *((f"parameters.{p.path}", p.validated_by, studies) for p in loaded.parameters),
        *((f"criteria.hypotheses.{h.id}", h.experiments, loaded.experiments) for h in hypotheses.values()),
        *((f"experiments.{e.id}", e.hypotheses, hypotheses) for e in loaded.experiments.values()),
        *((f"decisions.{d.id}", d.depends_on, decisions) for d in decisions.values()),
        *((f"decisions.{d.id}", d.validated_by, studies) for d in decisions.values()),
        *((f"pipeline.{ph.id}", ph.equations, loaded.equations) for ph in loaded.pipeline),
        *((f"pipeline.{ph.id}", ph.decisions, decisions) for ph in loaded.pipeline),
        *((f"goals.{g.id}", g.hypotheses, hypotheses) for g in loaded.goals.goals.values()),
    ]
    for where, ids, known in cited:
        missing = [ref for ref in ids if ref not in known]
        if missing:
            raise RegistryError(f"{where}: cites unknown IDs {missing}")


# Typed module attributes resolved on first use by __getattr__ (PEP 562): `registry.parameters` reads the
# repo's registries without an explicit load() call, and pyright still knows each attribute's type.
parameters: Parameters
equations: Mapping[str, Equation]
experiments: Mapping[str, Experiment]
criteria: Criteria
claims: Claims
milestones: Milestones
pipeline: tuple[Phase, ...]
goals: Goals
decisions: Mapping[str, Decision]


def __getattr__(name: str) -> Any:
    if name in Registry.__dataclass_fields__:
        return getattr(load(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

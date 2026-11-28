"""Registry loader (T0-1, D48): every parameter loads with a unit and a status; unknown keys raise."""

import dataclasses
import datetime as dt
import shutil
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from myoform import registry


def _raw(stem: str) -> Any:
    return yaml.safe_load((registry.REGISTRIES_DIR / f"{stem}.yaml").read_text(encoding="utf-8"))


RAW_PARAMETERS = _raw("parameters")


def test_every_parameter_loads_with_unit_and_status() -> None:
    """T0-1 acceptance: each mapping entry of parameters.yaml loads with its own unit and a known status."""
    loaded = {param.path: param for param in registry.load().parameters}
    in_file = {
        f"{group}.{name}": entry
        for group, entries in RAW_PARAMETERS.items()
        if isinstance(entries, dict)
        for name, entry in entries.items()
        if isinstance(entry, dict)
    }
    assert in_file
    assert set(loaded) == set(in_file)
    for path, param in loaded.items():
        assert param.unit.strip(), path
        assert param.status in typing.get_args(registry.Status), path
        assert (param.unit, param.status) == (in_file[path]["unit"], in_file[path]["status"])


def test_style_guide_access_matches_file() -> None:
    """`registry.parameters.<group>.<name>` (17-code-style) returns the value, unit and status on file."""
    on_file = RAW_PARAMETERS["protocol"]["s1_basic_cycle_length"]
    bcl = registry.parameters.protocol.s1_basic_cycle_length
    assert (bcl.value, bcl.unit, bcl.status) == (on_file["value"], on_file["unit"], on_file["status"])
    assert registry.parameters.get("protocol.s1_basic_cycle_length") is bcl
    assert registry.parameters.coupling.notes["decision"] == RAW_PARAMETERS["coupling"]["decision"]


@pytest.mark.parametrize(
    "lookup",
    [
        lambda: registry.parameters.protocol.s1_cout,
        lambda: registry.parameters.protocl,
        lambda: registry.parameters.get("protocol.s1_cout"),
        lambda: registry.not_a_registry,
    ],
)
def test_unknown_lookup_raises(lookup: Callable[[], Any]) -> None:
    """A misspelled name in code raises instead of returning a default."""
    with pytest.raises((KeyError, AttributeError)):
        lookup()


def test_unknown_parameter_suggests_close_name() -> None:
    """The error names the nearest real key so a typo is quick to fix."""
    with pytest.raises(registry.UnknownKeyError, match="did you mean s1_count"):
        registry.parameters.get("protocol.s1_cout")


def _copy_registries(tmp_path: Path) -> Path:
    target = tmp_path / "registries"
    shutil.copytree(registry.REGISTRIES_DIR, target)
    return target


NEW_ENTRY = {"value": 1, "unit": "-", "status": "design"}
BROKEN_PARAMETERS = [
    (lambda c: c["protocol"]["s1_count"].update(untis="-"), r"unknown keys \['untis'\]"),
    (lambda c: c["protocol"]["s1_count"].pop("unit"), r"missing keys \['unit'\]"),
    (lambda c: c["protocol"]["s1_count"].update(status="verifed"), "is not one of"),
    (lambda c: c["protocol"]["s1_count"].update(value=None), "needs a value or a range"),
    (lambda c: c["protocol"]["s2_coupling_intervals"].update(validated_by="V01"), "expected a list"),
    (lambda c: c["coupling"].update(gain_typo=0.5), "gain_typo: unknown key"),
    (lambda c: c["coupling"]["gain"].update(value=99.0), "outside its range"),
    (lambda c: c["coupling"]["gain"].update(range=[3.0, -0.5]), r"range must be \[low, high\]"),
    (lambda c: c["coupling"]["gain"].update(range=[float("nan"), 3.0]), "NaN or infinite"),
    (lambda c: c["coupling"]["hill_n"].update(value="two"), "must be a number"),
    (lambda c: c["protocol"]["s1_count"].update(unit="  "), "blank unit"),
    (lambda c: c["protocol"]["s1_count"].update(decision="banana"), "not a decision ID"),
    (lambda c: c["coupling"].update(decision="banana"), "not a decision ID"),
    (lambda c: c["patient_chart"]["area_distortion_bound"].update(validated_by=["v16"]), "study IDs"),
    (lambda c: c["in_vivo_counterpoint"].update(status="VERIFed"), "is not one of"),
    (lambda c: c["protocol"].update(notes=NEW_ENTRY), "not an attribute of ParameterGroup"),
    (lambda c: c["protocol"].update(_s1_count=NEW_ENTRY), "must be an identifier"),
    (lambda c: c["protocol"].update({"s1-count": NEW_ENTRY}), "must be an identifier"),
    (lambda c: c["protocol"].update({True: NEW_ENTRY}), "True at line .* is not a string"),
    (lambda c: c.update(get={"s1_count": NEW_ENTRY}), "not an attribute of Parameters"),
    (lambda c: c.update(schema_version=2), "schema_version"),
    (lambda c: c.update(schema_version=True), "schema_version"),
]


@pytest.mark.parametrize(("edit", "message"), BROKEN_PARAMETERS)
def test_broken_parameters_file_raises(tmp_path: Path, edit: Callable[[Any], None], message: str) -> None:
    """A typo, missing field, wrong type, bad range, bad ID or bad name in parameters.yaml fails the load."""
    target = _copy_registries(tmp_path)
    content = _raw("parameters")
    edit(content)
    (target / "parameters.yaml").write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    with pytest.raises(registry.RegistryError, match=message):
        registry.load(target)


def test_duplicate_key_raises(tmp_path: Path) -> None:
    """PyYAML keeps the last of two equal keys; the loader refuses the file instead."""
    target = _copy_registries(tmp_path)
    path = target / "parameters.yaml"
    duplicate = "protocol: {s1_count: {value: 1, unit: '-', status: design}}\n"
    path.write_text(path.read_text(encoding="utf-8") + duplicate, encoding="utf-8")
    with pytest.raises(registry.RegistryError, match=r"parameters\.yaml: duplicate key 'protocol'"):
        registry.load(target)


def test_yaml_syntax_error_names_the_file(tmp_path: Path) -> None:
    """A YAML syntax error surfaces as RegistryError with the file name."""
    target = _copy_registries(tmp_path)
    (target / "parameters.yaml").write_text("protocol: {s1_count: [", encoding="utf-8")
    with pytest.raises(registry.RegistryError, match=r"parameters\.yaml: "):
        registry.load(target)


def test_values_are_typed() -> None:
    """Ranges load as floats and list values as tuples."""
    loaded = registry.load().parameters
    assert all(isinstance(bound, float) for p in loaded if p.range for bound in p.range)
    assert isinstance(loaded.protocol.s2_coupling_intervals.value, tuple)


def test_registry_is_cached_and_read_only() -> None:
    """One load per process; loaded records and tables cannot be changed in place."""
    loaded = registry.load()
    assert registry.load() is loaded
    assert registry.load(registry.REGISTRIES_DIR.parent / "registries") is loaded
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.parameters.protocol.s1_count.value = 0  # type: ignore[misc]
    with pytest.raises(TypeError):
        loaded.parameters.groups["extra"] = loaded.parameters.protocol  # type: ignore[index]


BROKEN_FILES = [
    ("equations", lambda c: c["EQ-MONO"].update(units="mV"), r"unknown keys \['units'\]"),
    ("experiments", lambda c: c["E01"].pop("title"), r"missing keys \['title'\]"),
    ("criteria", lambda c: c["hypotheses"]["H1"].update(experiments="E01"), "expected a list"),
    ("milestones", lambda c: c["milestones"]["M1"].update(due="Dec 1"), "not an ISO date"),
    ("claims", lambda c: c.update(extra_section={}), r"unknown keys \['extra_section'\]"),
    ("pipeline", lambda c: c["phases"][0].update(stage="x"), r"unknown keys \['stage'\]"),
    ("goals", lambda c: c.update(schema_version=2), "schema_version"),
    ("decisions", lambda c: c["D01"].update(id="D02"), "does not match"),
    (
        "claims",
        lambda c: c["claims"]["C-GAP-1"].update(evidence={"citaton": "x"}),
        r"unknown keys \['citaton'\]",
    ),
    ("claims", lambda c: c["claims"]["C-GAP-1"].update(evidence={}), "evidence names no pointer"),
    ("claims", lambda c: c["claims"]["C-GAP-1"].update(status="suported"), "is not one of"),
    ("decisions", lambda c: c["D01"]["options"][0].update(weigthed=1.0), r"unknown keys \['weigthed'\]"),
    (
        "decisions",
        lambda c: c["D01"]["options"][0]["scores"].update(validty=3),
        r"unknown keys \['validty'\]",
    ),
    ("decisions", lambda c: c["D01"].update(choice_option="none of them"), "names none of the options"),
    ("decisions", lambda c: c["D01"].update(status="chosne"), "is not one of"),
    ("decisions", lambda c: c["D01"].update(depends_on=["D99"]), r"cites unknown IDs \['D99'\]"),
    ("experiments", lambda c: c["E01"].update(tier="MUTS"), "is not one of"),
    ("experiments", lambda c: c["E01"].update(hypotheses=["H9"]), r"cites unknown IDs \['H9'\]"),
    ("criteria", lambda c: c["follow_up_reserve"].update(share_of_production_budget=1.5), r"not in \[0, 1\]"),
    ("milestones", lambda c: c["kill_switches"]["K1"].update(date="2026-W49-3"), "not an ISO date"),
    ("pipeline", lambda c: c["phases"].append(dict(c["phases"][0])), "duplicate phase IDs"),
    (
        "goals",
        lambda c: c["forbidden_claims"][0].update(pattern="(unclosed"),
        "not a valid regular expression",
    ),
    (
        "parameters",
        lambda c: c["protocol"]["sustained_threshold"].update(decision="D99"),
        "cites unknown IDs",
    ),
]


@pytest.mark.parametrize(("stem", "edit", "message"), BROKEN_FILES)
def test_broken_registry_file_raises(
    tmp_path: Path, stem: str, edit: Callable[[Any], None], message: str
) -> None:
    """A typo, missing field, wrong type, closed-set violation or unknown cited ID fails the load."""
    target = _copy_registries(tmp_path)
    content = _raw(stem)
    edit(content)
    (target / f"{stem}.yaml").write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    with pytest.raises(registry.RegistryError, match=message):
        registry.load(target)


def test_every_registry_file_has_a_typed_field() -> None:
    """A new registries/*.yaml file fails here until the loader reads it."""
    stems = {path.stem for path in registry.REGISTRIES_DIR.glob("*.yaml")}
    assert stems == {field.name for field in dataclasses.fields(registry.Registry)}


KEYED_TABLES = [
    ("equations", ()),
    ("experiments", ()),
    ("decisions", ()),
    ("criteria", ("hypotheses",)),
    ("criteria", ("exploratory",)),
    ("claims", ("claims",)),
    ("milestones", ("milestones",)),
    ("milestones", ("kill_switches",)),
    ("goals", ("goals",)),
]


@pytest.mark.parametrize(("stem", "keys"), KEYED_TABLES)
def test_keyed_tables_keep_every_entry(stem: str, keys: tuple[str, ...]) -> None:
    """Every ID in the file is loaded, in file order, and carries its own key as `id`."""
    table, on_file = getattr(registry.load(), stem), _raw(stem)
    for key in keys:
        table, on_file = getattr(table, key), on_file[key]
    assert list(table) == list(on_file)
    assert all(entry.id == key for key, entry in table.items())


def test_records_are_typed_and_read_only() -> None:
    """Dates parse to datetime.date, lists to tuples; tables reject unknown IDs and new entries."""
    loaded = registry.load()
    assert isinstance(loaded.milestones.code_freeze, dt.date)
    assert all(isinstance(m.due, dt.date) for m in loaded.milestones.milestones.values())
    assert all(isinstance(k.date, dt.date) for k in loaded.milestones.kill_switches.values())
    assert isinstance(loaded.criteria.hypotheses["H1"].experiments, tuple)
    assert registry.equations is loaded.equations
    with pytest.raises(KeyError):
        loaded.equations["EQ-NOPE"]
    with pytest.raises(TypeError):
        loaded.equations["EQ-NEW"] = loaded.equations["EQ-MONO"]  # type: ignore[index]

"""Validation failures retain expectations, evidence and causal structure."""

import ast
import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from aind_ephys_ibl_gui_conversion.conversion_plan import build_conversion_plan
from aind_ephys_ibl_gui_conversion.diagnostics import (
    Diagnostic,
    DiagnosticReport,
)
from aind_ephys_ibl_gui_conversion.inventory import build_inventory
from aind_ephys_ibl_gui_conversion.plan_diagnostics import (
    PLAN_CHECKS,
    PLAN_PREREQUISITES,
    plan_report,
)

from .test_inventory import sources


def _diagnostic(**kwargs):
    return Diagnostic(
        code="example.required_input",
        message="The required input could not be read.",
        expected="Readable input metadata.",
        observed={"error_type": "PermissionError"},
        next_step="Check the worker's access to the selected asset.",
        **kwargs,
    )


def test_grouped_roots_preserve_every_location_and_hide_cascades():
    roots = tuple(
        _diagnostic(subject={"collection": f"ProbeA-{i}"}) for i in range(12)
    )
    consequence = replace(
        _diagnostic(),
        code="example.selection_blocked",
        message="Selection could not run.",
        outcome="blocked",
        caused_by=tuple(d.id for d in roots),
    )
    report = DiagnosticReport((*roots, consequence))
    text = report.render()
    assert text.count("The required input could not be read.") == 1
    assert "Affected (12)" in text
    assert "7 more" in text
    assert "Selection could not run" not in text
    assert len(report.to_dict()["diagnostics"]) == 13
    restored = DiagnosticReport(
        tuple(
            Diagnostic(**{k: v for k, v in item.items() if k != "id"})
            for item in json.loads(json.dumps(report.to_dict()))["diagnostics"]
        )
    )
    assert restored.render() == text


@pytest.mark.parametrize("defect", ["missing", "cycle", "duplicate"])
def test_broken_cause_graph_cannot_silently_hide_errors(defect):
    root = _diagnostic()
    if defect == "duplicate":
        entries = (root, root)
    else:
        entries = (
            replace(
                root, caused_by=(root.id if defect == "cycle" else "absent",)
            ),
        )
    with pytest.raises(ValueError):
        DiagnosticReport(entries)


def test_nested_credentials_are_redacted_without_breaking_ids_or_json():
    root = _diagnostic(subject={"path": "https://host/object?token=secret"})
    child = replace(
        _diagnostic(),
        code="example.blocked",
        caused_by=(root.id,),
        outcome="blocked",
    )
    encoded = DiagnosticReport((root, child)).to_dict()
    assert "token=secret" not in json.dumps(encoded)
    restored = DiagnosticReport(
        tuple(
            Diagnostic(**{k: v for k, v in item.items() if k != "id"})
            for item in encoded["diagnostics"]
        )
    )
    assert restored.diagnostics[0].id == root.id
    assert restored.diagnostics[1].caused_by == child.caused_by


def test_errors_precede_warnings_and_annotation_locations_remain_visible():
    warning = replace(
        _diagnostic(subject={"collection": "ProbeA"}), severity="warning"
    )
    error = _diagnostic(
        subject={
            "path": "annotations.json",
            "layer": "Track1",
            "column": "histology_track_id",
        }
    )
    text = DiagnosticReport((warning, error)).render()
    assert text.index("annotations.json") < text.index("Affected (1): ProbeA")
    assert "Track1" in text
    assert "histology_track_id" in text


def test_large_report_has_bounded_summary_and_complete_evidence():
    entries = tuple(
        replace(_diagnostic(), observed={"detail": str(i) * 1000})
        for i in range(100)
    )
    report = DiagnosticReport(entries).to_dict()
    assert len(report["summary"]) <= 12000
    assert len(report["diagnostics"]) == 100


def test_every_planner_check_has_a_diagnostic_contract():
    import aind_ephys_ibl_gui_conversion.conversion_plan as module

    tree = ast.parse(Path(module.__file__).read_text())
    codes = {
        call.args[1].value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "_issue"
        and isinstance(call.args[1], ast.Constant)
    }
    assert codes == set(PLAN_CHECKS)
    assert set(PLAN_PREREQUISITES).issubset(PLAN_CHECKS)
    assert all(
        set(required).issubset(
            set(PLAN_CHECKS) | {"input_inspection", "source_provenance"}
        )
        for required in PLAN_PREREQUISITES.values()
    )
    assert all(
        len(parts) == 3 and all(parts) for parts in PLAN_CHECKS.values()
    )


def test_service_error_code_survives_without_credential_bearing_strings():
    from .test_inventory import MemoryStore

    class Denied(Exception):
        response = {
            "Error": {
                "Code": "AccessDenied",
                "Message": "https://host?token=secret",
            }
        }

    class Unreadable(MemoryStore):
        def directories(self, _path):
            raise Denied("https://host?token=secret")

    inventory = build_inventory(
        [
            ({"key": "raw", "role": "raw"}, Unreadable({})),
            ({"key": "sort", "role": "sorted", "source_keys": ["raw"]}, None),
        ]
    )
    report = plan_report(build_conversion_plan(inventory, "ProbeA", "sort"))
    assert "AccessDenied" in report.render()
    assert "secret" not in json.dumps(inventory)
    assert "secret" not in json.dumps(report.to_dict())


def test_missing_collection_names_available_streams_without_guessing_a_fix():
    path = Path(__file__).parent / "fixtures/inventory_858398.json.gz"
    with gzip.open(path, "rt") as handle:
        inventory = build_inventory(sources(json.load(handle)))
    plan = build_conversion_plan(inventory, "ProbeMissing", "sort")
    diagnostic = next(
        d
        for d in plan_report(plan).diagnostics
        if d.code.endswith("no_main_recording")
    )
    assert diagnostic.subject["collection"] == "ProbeMissing"
    assert "ProbeB-2" in diagnostic.observed["available_sorted_collections"]
    assert "ProbeB-2" in diagnostic.observed["available_recorded_collections"]
    assert "Verify" in diagnostic.next_step
    assert "bad sorting" not in plan_report(plan).render()


def test_uninspected_input_is_not_reported_as_an_empty_recording():
    path = Path(__file__).parent / "fixtures/inventory_858398.json.gz"
    with gzip.open(path, "rt") as handle:
        entries = sources(json.load(handle))
    entries[0] = (entries[0][0], None)
    inventory = build_inventory(entries)
    plan = build_conversion_plan(inventory, "ProbeA", "sort")
    report = plan_report(plan)
    text = report.render()
    assert "could not be inspected" in text
    assert "was not found" not in text
    blocked = next(
        d for d in report.diagnostics if d.code.endswith("no_main_recording")
    )
    assert blocked.outcome == "blocked"
    assert blocked.caused_by
    assert "was not found" not in blocked.message


def test_unsupported_preprocessing_is_reported_before_segment_consequences():
    path = Path(__file__).parent / "fixtures/inventory_860083_unsplit.json.gz"
    with gzip.open(path, "rt") as handle:
        inventory = json.load(handle)["inventory"]
    analyzer = next(
        a for a in inventory["sortings"] if a["segment_count"] == 3
    )
    analyzer["preprocessing_source"] = dict(
        status="unsupported",
        reason="unsupported_wrapper",
        **{"class": "FutureWrapper"},
        metadata_path="preprocessed/main.json",
    )
    plan = build_conversion_plan(inventory, "ProbeA-1", analyzer["asset"])
    report = plan_report(plan)
    assert "FutureWrapper" in report.render()
    assert "Changing the manifest does not resolve" in report.render()
    assert "could not be selected" not in report.render()
    assert {d.outcome for d in report.diagnostics} == {
        "unsupported",
        "blocked",
    }


def test_sampling_conflict_reports_values_instead_of_only_a_false_verdict():
    path = Path(__file__).parent / "fixtures/inventory_858398.json.gz"
    with gzip.open(path, "rt") as handle:
        inventory = build_inventory(sources(json.load(handle)))
    analyzer = next(
        a
        for a in inventory["sortings"]
        if a["stream"].endswith(".ProbeA") and a["experiment"] == "experiment1"
    )
    analyzer["sampling_frequency"] = 2500
    relationship = next(
        r
        for r in inventory["relationships"]
        if r["kind"] == "sorting_source" and r["source"] == analyzer["id"]
    )
    for checks in relationship["checks"].values():
        checks["sampling_frequency"] = False
    report = plan_report(build_conversion_plan(inventory, "ProbeA", "sort"))
    conflict = next(
        d
        for d in report.diagnostics
        if d.code.endswith("sorting_source_conflict")
    )
    assert conflict.observed["sampling_frequencies_hz"] == {
        "recorded": 30000,
        "sorting": 2500,
    }
    assert "probe_serials" in conflict.observed

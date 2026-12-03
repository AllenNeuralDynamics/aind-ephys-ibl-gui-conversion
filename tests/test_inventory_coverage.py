"""Declared streams are evidence of configuration, not recorded samples."""

import copy
import json

import pytest

from aind_ephys_ibl_gui_conversion.inventory import (
    build_inventory,
    inventory_slice,
)
from aind_ephys_ibl_gui_conversion.inventory_diagnostics import (
    attach_inventory_report,
    inventory_report,
)

from .test_inventory import retained as retained
from .test_inventory import sources
from .test_real_session_contracts import _inventory


def test_real_renamed_probe_declarations_warn_at_asset_level():
    inventory = copy.deepcopy(_inventory("856493"))
    report = inventory_report(inventory)
    diagnostic = next(
        d
        for d in report.diagnostics
        if str(d.subject["asset"]).startswith("ecephys_856493_2026-07-23")
    )
    assert diagnostic.severity == "warning"
    assert diagnostic.outcome == "unknown"
    assert diagnostic.observed["unmatched_probe_declarations"] == 12
    assert diagnostic.observed["experiments"] == [
        "experiment2",
        "experiment3",
        "experiment4",
    ]
    assert all("ProbeA-" in e["stream"] for e in diagnostic.evidence)
    assert "do not prove samples were recorded" in diagnostic.next_step
    assert "recording coverage is unverified" in diagnostic.message
    assert report.facts["recording_coverage"] == "unverified"
    attach_inventory_report(inventory)
    saved = json.loads(json.dumps(inventory))["diagnostic_report"]
    saved_diagnostic = next(
        d for d in saved["diagnostics"] if d["id"] == diagnostic.id
    )
    assert saved_diagnostic["evidence"] == [
        dict(e) for e in diagnostic.evidence
    ]
    assert "configured streams" in saved["summary"]
    # Missing declarations must not leak from July 23 into another source.
    july22 = inventory_slice(
        inventory, None, "a4d0e94d-e31a-41aa-98eb-6d819e868822"
    )
    assert all(
        e["asset"] != "0a1689c3-a277-4915-a0ea-c326de837b86"
        for d in july22["diagnostic_report"]["diagnostics"]
        for e in d["evidence"]
    )
    july23 = inventory_slice(
        inventory, None, "c826f966-f39c-4a91-a44e-7c1d973a1d60"
    )
    assert (
        july23["diagnostic_report"]["facts"]["recording_coverage"]
        == "unverified"
    )


@pytest.mark.parametrize(
    "stream,identifiers,warning",
    [
        ("Node#Neuropix-PXI-111.ProbeA-1", [], True),
        ("Node#custom", ["neuropixels.electrode"], True),
        ("Node#NI-DAQmx-112.PXIe-6341", [], False),
    ],
)
def test_probe_declarations_are_distinct_from_auxiliary_streams(
    stream,
    identifiers,
    warning,
):
    inventory = {
        "assets": [{"key": "raw"}],
        "recorded_streams": [
            {
                "id": "header",
                "asset": "raw",
                "metadata_path": "structure.oebin",
                "experiment": "experiment2",
                "stream": stream,
                "channel_identifiers": identifiers,
            }
        ],
        "findings": [
            {"code": "header_without_compressed_recording", "record": "header"}
        ],
    }
    attach_inventory_report(inventory)
    assert ("diagnostic_report" in inventory) == warning
    if not warning:
        assert inventory_report(inventory).facts == {}


def test_discovery_attaches_warning_from_existing_metadata(retained):
    files = copy.deepcopy(retained)
    # Remove a whole compressed recording, preserving its original header.
    prefix = next(
        path.rsplit("/", 1)[0] + "/"
        for path in files["raw"]
        if "experiment2_" in path
        and "Neuropix" in path
        and path.endswith("/.zattrs")
    )
    files["raw"] = {
        p: value
        for p, value in files["raw"].items()
        if not p.startswith(prefix)
    }
    inventory = build_inventory(sources(files))
    report = inventory["diagnostic_report"]
    assert report["diagnostics"][0]["severity"] == "warning"
    assert (
        report["diagnostics"][0]["observed"]["unmatched_probe_declarations"]
        == 1
    )
    assert inventory["metadata_complete"]
    assert (
        inventory_report(build_inventory(sources(retained))).diagnostics == ()
    )

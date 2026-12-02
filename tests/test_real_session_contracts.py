"""Established recording workflows must survive planner changes offline."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import pytest

from aind_ephys_ibl_gui_conversion.coherence_policy import (
    coherence_block_status,
)
from aind_ephys_ibl_gui_conversion.conversion_plan import build_conversion_plan
from aind_ephys_ibl_gui_conversion.inventory import inventory_slice
from aind_ephys_ibl_gui_conversion.planned_extraction import (
    validate_execution_plan,
)

# These expectations describe the supported acquisition workflows. Do not
# regenerate them from planner output when an implementation changes.
QUADBASE = {
    f"Probe{probe}-{shank + 1}": [shank]
    for probe in "ABC"
    for shank in range(4)
}
MIXED = {
    "ProbeA": [0, 1, 2, 3],
    "ProbeB": [0, 1, 2, 3],
    **{f"ProbeC-{shank + 1}": [shank] for shank in range(4)},
}
JULY22 = {
    "ProbeA": [0, 1, 2, 3],
    **{f"ProbeB-{shank + 1}": [shank] for shank in range(4)},
}
JULY23 = {f"ProbeC-{shank + 1}": [shank] for shank in range(4)}
FOUR_SHANK = {"ProbeA": [0, 1, 2, 3], "ProbeB": [0, 1, 2, 3]}
SOURCES = [
    ("860083", "83b41233-a35c-4a00-a2d9-30c8f38800ca", QUADBASE),
    ("860083", "b5c53136-e28f-4566-9649-1468ded160d2", QUADBASE),
    ("860083", "dd53538b-d5d8-4152-9eaa-898ced8c9469", QUADBASE),
    ("854005", "1b9d75e7-575b-427a-994f-eae76b22b4bf", MIXED),
    ("854005", "7e3e534e-f1e2-455d-bc1d-786446df796c", MIXED),
    ("856493", "a4d0e94d-e31a-41aa-98eb-6d819e868822", JULY22),
    ("856493", "c826f966-f39c-4a91-a44e-7c1d973a1d60", JULY23),
    ("795380", "b1044542-8614-4801-9085-6123280db1c2", FOUR_SHANK),
    (
        "795380",
        "bec5fca7-dbde-48bf-9845-446596decbde",
        {"ProbeA": [0, 1, 2, 3]},
    ),
    ("795380", "c47b2e5c-eaa8-4c59-9c64-7ab868a28df0", FOUR_SHANK),
]


@lru_cache(maxsize=4)
def _inventory(mouse):
    """Read captured observations without signals, credentials or a network."""
    path = (
        Path(__file__).parent / "fixtures/real_sessions" / f"{mouse}.json.gz"
    )
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.mark.parametrize(
    "mouse,asset,collection,physical_shanks",
    [
        pytest.param(
            mouse,
            asset,
            collection,
            shanks,
            id=f"{mouse}-{asset[:8]}-{collection}",
        )
        for mouse, asset, collections in SOURCES
        for collection, shanks in collections.items()
    ],
)
def test_real_session_keeps_main_surface_and_physical_shanks(
    mouse,
    asset,
    collection,
    physical_shanks,
):
    inventory = _inventory(mouse)
    plan = build_conversion_plan(inventory, collection, asset)
    validate_execution_plan(
        plan, inventory_slice(inventory, collection, asset)
    )
    assert plan["status"] == "ready"
    assert plan["main_recording"]["experiment"] == "experiment1"
    assert plan["shank_coverage"] == {
        "recorded": physical_shanks,
        "sorted": physical_shanks,
        "missing": [],
    }
    selected = [r for r in plan["continuous_inputs"] if r["selected"]]
    mains = [r for r in selected if r["role"] == "main"]
    surfaces = [r for r in selected if r["role"] == "surface"]
    expected_surface = {
        "860083": 2,
        "854005": 12 if len(physical_shanks) == 4 else 3,
        "856493": 0
        if collection in JULY23
        else (12 if len(physical_shanks) == 4 else 3),
        "795380": 8,
    }[mouse]
    assert len(mains) == 1
    assert len(surfaces) == expected_surface
    assert len(selected) == 1 + expected_surface
    assert coherence_block_status(
        "surface", (r["role"] for r in selected)
    ) == ("available" if expected_surface else "omitted")
    # Surface-only coherency must have usable blocks in these workflows,
    # except the July 23 acquisition, which really has only a main block.
    assert all(
        r["role_evidence"] == "compatible_non_main_presumed_surface"
        for r in surfaces
    )
    assert all(r["asset"] == mains[0]["asset"] for r in surfaces)
    assert mains[0]["id"] == plan["main_recording"]["id"]


@pytest.mark.parametrize("shank", range(1, 5))
def test_real_manifest_probe_mismatch_is_not_silently_remapped(shank):
    inventory = _inventory("856493")
    plan = build_conversion_plan(
        inventory, f"ProbeA-{shank}", "c826f966-f39c-4a91-a44e-7c1d973a1d60"
    )
    assert plan["status"] == "blocked"
    assert plan["main_recording"] is None
    assert "no_main_recording" in {f["code"] for f in plan["findings"]}


@pytest.mark.parametrize("mouse", ["860083", "856493", "854005", "795380"])
def test_real_session_planning_does_not_rewrite_observations(mouse):
    inventory = _inventory(mouse)
    before = json.dumps(inventory, sort_keys=True)
    for case_mouse, asset, collections in SOURCES:
        if case_mouse == mouse:
            for collection in collections:
                build_conversion_plan(inventory, collection, asset)
    assert json.dumps(inventory, sort_keys=True) == before

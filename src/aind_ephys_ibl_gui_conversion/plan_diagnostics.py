"""Conversion expectations and evidence, owned by the conversion library."""

from __future__ import annotations

from typing import Any

from aind_diagnostics import (
    Diagnostic,
    DiagnosticReport,
)

# Every planner finding has an explanation, an expectation and an action.
# Adding a validation rule requires registering its diagnostic contract here.
PLAN_CHECKS = {
    "no_main_recording": (
        (
            "The requested ephys collection was not found in "
            "the inspected recording."
        ),
        "A primary recording stream matching the requested collection.",
        (
            "Verify ephys_collection against the available "
            "streams and intended histology tracks."
        ),
    ),
    "invalid_main_override": (
        "The main recording override cannot be used.",
        "An inventoried recording with a known positive duration.",
        "Choose a listed recording ID with complete sampling metadata.",
    ),
    "ambiguous_primary_stream": (
        "Several recorded streams match this collection.",
        "One identifiable primary stream within the selected raw sources.",
        (
            "Review the candidate streams and supply an "
            "explicit main recording override."
        ),
    ),
    "main_duration_unknown": (
        (
            "The main recording cannot be chosen because "
            "sampling metadata is incomplete."
        ),
        "Known sample counts and sampling rates for every candidate.",
        (
            "Inspect the referenced recording metadata; "
            "restore missing metadata before retrying."
        ),
    ),
    "main_duration_tie": (
        "Several recordings share the longest recorded duration.",
        "A unique longest recording, or an explicit main recording override.",
        (
            "Review the candidate durations and choose the "
            "intended main recording explicitly."
        ),
    ),
    "main_segment_duration_tie": (
        "Several segments share the longest recorded duration.",
        "An unambiguous main segment.",
        (
            "Review the segment membership and conversion "
            "decisions; do not combine local clocks."
        ),
    ),
    "segment_mapping_unverified": (
        (
            "The sorting segments cannot be matched to the "
            "main recording segment."
        ),
        (
            "Verified source provenance and matching segment "
            "sample counts across all groups."
        ),
        (
            "Inspect the retained preprocessing descriptions "
            "and segment counts; unsupported operations need "
            "converter support."
        ),
    ),
    "sorting_family_unresolved": (
        "A unique compatible spike-sorting result could not be selected.",
        (
            "One analyzer family matching the selected main "
            "recording and segment."
        ),
        (
            "Review the candidate sorting results and source "
            "checks before choosing an override."
        ),
    ),
    "sorting_asset_ambiguous": (
        "The requested sorting asset is absent or ambiguous.",
        "Exactly one sorting asset matching sorted_recording.",
        "Verify the sorted_recording name or asset ID in the manifest.",
    ),
    "main_source_asset_unknown": (
        "The sorting result does not identify its raw source asset.",
        "An explicit raw source reference, independent of duration.",
        (
            "Restore the sorting asset's input references or "
            "provide a verified main recording override."
        ),
    ),
    "sorting_source_conflict": (
        "The sorting metadata conflicts with the selected raw recording.",
        (
            "Matching sample counts, rate, physical contacts,"
            " source path and experiment."
        ),
        (
            "Check that the raw and sorted assets belong "
            "together; do not waive conflicting metadata."
        ),
    ),
    "sorting_source_unverified": (
        (
            "Required evidence linking the sorting to the raw"
            " recording is missing."
        ),
        "Known sampling, physical contacts and retained source identity.",
        (
            "Inspect the referenced analyzer metadata and "
            "restore the missing source evidence."
        ),
    ),
    "ambiguous_sorting_source": (
        "The sorting result has several candidate raw sources.",
        "One verified source recording.",
        (
            "Review the source candidates and select the "
            "intended main recording explicitly."
        ),
    ),
    "sorting_identity_unknown": (
        "The sorting result's experiment or recording identity is unknown.",
        "An identifiable experiment and sorting recording label.",
        (
            "Inspect the sorting metadata and its retained "
            "preprocessing description."
        ),
    ),
    "overlapping_sorting_representations": (
        (
            "The selected sorting family contains duplicate "
            "or mixed group representations."
        ),
        "One nonoverlapping representation of each analyzer group.",
        (
            "Choose a consistent sorting result rather than "
            "combining duplicate outputs."
        ),
    ),
    "overlapping_analyzer_contacts": (
        "Several selected analyzers contain the same physical contacts.",
        "Disjoint physical contacts across independently sorted groups.",
        (
            "Inspect the analyzer groups and select a "
            "nonoverlapping sorting representation."
        ),
    ),
    "analyzer_channel_geometry_mismatch": (
        "An analyzer's channel count disagrees with its probe geometry.",
        "One physical contact description per analyzer channel.",
        "Inspect or regenerate the analyzer's channel metadata.",
    ),
    "analyzer_contact_geometry_conflict": (
        "An analyzer's physical contacts disagree with the raw recording.",
        "Analyzer contacts that match the recorded probe and coordinates.",
        "Verify the selected raw and sorted assets and their probe metadata.",
    ),
    "shank_coverage_unknown": (
        "Physical shank coverage cannot be established.",
        (
            "Known physical contact and shank identities for "
            "raw and sorted channels."
        ),
        (
            "Inspect the probe geometry; analyzer group "
            "numbers do not establish physical shanks."
        ),
    ),
    "main_shanks_without_sorting": (
        "Some recorded physical shanks have no sorting output.",
        "Sorting coverage for each recorded physical shank.",
        (
            "Review upstream sorting outcomes; available "
            "shanks can still be converted."
        ),
    ),
    "acquisition_recording_mapping_unverified": (
        (
            "The selected segment cannot be related to the "
            "available acquisition headers."
        ),
        (
            "Compatible acquisition headers and a verified "
            "segment correspondence."
        ),
        (
            "Inspect the acquisition headers and retained "
            "source provenance; folder order alone is "
            "insufficient."
        ),
    ),
    "acquisition_header_metadata_unverified": (
        (
            "Required sampling or channel metadata is missing"
            " from an acquisition header."
        ),
        "A known sampling rate and channel count.",
        "Restore or correct the referenced acquisition metadata.",
    ),
    "acquisition_header_metadata_conflict": (
        "Acquisition header metadata conflicts with the compressed recording.",
        "Matching sampling rates and channel counts.",
        (
            "Verify that the acquisition headers and "
            "compressed data describe the same recording."
        ),
    ),
    "continuous_input_unresolved": (
        "A recording block cannot be used for continuous measurements.",
        (
            "Compatible probe geometry and verified AP/LFP "
            "timing when applicable."
        ),
        (
            "Review the block's recorded reason and timing "
            "evidence before retrying."
        ),
    ),
    "inventory_metadata_incomplete": (
        "Input inspection did not collect all required metadata.",
        "Complete readable metadata for the declared input assets.",
        (
            "Resolve the input inspection errors before "
            "selecting conversion inputs."
        ),
    ),
}

# A failed prerequisite blocks a later check; it is not a second root cause.
# The two context groups contain inspection/provenance diagnoses from inputs.
PLAN_PREREQUISITES = {
    "no_main_recording": ("input_inspection",),
    "inventory_metadata_incomplete": ("input_inspection",),
    "segment_mapping_unverified": ("source_provenance",),
    "sorting_source_unverified": ("source_provenance",),
    "acquisition_recording_mapping_unverified": (
        "segment_mapping_unverified",
    ),
    "sorting_family_unresolved": (
        "segment_mapping_unverified",
        "main_segment_duration_tie",
    ),
}


def inspection_diagnostic(
    finding: dict[str, Any], asset: dict[str, Any]
) -> Diagnostic:
    """Distinguish an uninspected source from an inspected empty source."""
    if finding["code"] in {
        "native_wideband_stream_absent",
        "native_neuropixels_stream_absent",
    }:
        return Diagnostic(
            code=f"inventory.{finding['code']}",
            message=(
                "The Open Ephys headers have no supported Neuropixels stream."
            ),
            expected="A native Neuropixels stream or transformed asset.",
            observed={},
            next_step="Check the headers or use the transformed asset.",
            subject=dict(
                asset=asset.get("name") or finding["asset"],
                path=finding["path"],
            ),
            evidence=(dict(asset=finding["asset"], path=finding["path"]),),
            outcome="unknown",
        )
    if finding["code"] == "no_recording_layout":
        return Diagnostic(
            code="inventory.no_recording_layout",
            message="The raw asset has no supported recording directory.",
            expected=(
                "A transformed recording or native Open Ephys Record Node "
                "directory "
                "at the asset root or directly under ecephys/."
            ),
            observed={},
            next_step=(
                "Check the worker's raw asset mount and its layout. "
                "If the recording is stored in a different format, use "
                "the clipped or compressed asset for this session."
            ),
            subject=dict(asset=asset.get("name") or finding["asset"]),
            evidence=(dict(asset=finding["asset"], path=finding.get("path")),),
            outcome="unknown",
        )
    return Diagnostic(
        code="inventory." + finding["code"],
        message=(
            "A required metadata file is missing."
            if finding["code"] == "missing_metadata"
            else "Required input metadata could not be inspected."
        ),
        expected="Readable metadata from the declared input asset.",
        observed=dict(
            inspection=finding["code"],
            error_type=finding.get("detail"),
            **(finding.get("error") or {}),
        ),
        next_step=(
            "Check the asset's availability and worker "
            "access, then inspect the referenced metadata. "
            "Missing access does not establish missing data."
        ),
        subject=dict(
            asset=asset.get("name") or finding["asset"],
            path=finding.get("path"),
        ),
        evidence=(dict(asset=finding["asset"], path=finding.get("path")),),
        outcome="failed"
        if finding["code"] == "missing_metadata"
        else "unknown",
    )


def diagnose_plan(
    plan: dict[str, Any], inventory: dict[str, Any]
) -> list[Diagnostic]:
    "Explain a saved decision and link consequences to their prerequisites."
    assets = {a["key"]: a for a in inventory["assets"]}
    main_asset = assets.get(
        (plan.get("main_recording") or {}).get("asset"), {}
    )
    subject = dict(
        collection=plan["scope"]["collection"],
        recording=main_asset.get("name")
        or plan["scope"].get("sorted_recording"),
    )
    inspection = [
        inspection_diagnostic(f, assets.get(f["asset"], {}))
        for f in inventory.get("findings", [])
        if f["code"]
        in {
            "source_unavailable",
            "source_scan_incomplete",
            "unreadable_metadata",
            "record_scan_incomplete",
            "missing_metadata",
            "unknown_segment_structure",
            "invalid_array_shape",
            "no_recording_layout",
            "native_wideband_stream_absent",
            "native_neuropixels_stream_absent",
        }
    ]
    diagnostics = list(inspection)
    families = {a for f in plan["sorting_families"] for a in f["analyzer_ids"]}
    provenance = []
    for analyzer in inventory.get("sortings", []):
        source = analyzer.get("preprocessing_source")
        if (
            analyzer["id"] not in families
            or not source
            or source.get("status") == "observed"
        ):
            continue
        diagnostic = Diagnostic(
            code="conversion.preprocessing_source_unresolved",
            message=(
                "The converter cannot interpret the sorting "
                "result's retained source description."
            ),
            expected=(
                "A supported preprocessing chain that preserves "
                "identifiable segment clocks."
            ),
            observed={
                k: source[k]
                for k in ("status", "reason", "class")
                if k in source
            },
            next_step=(
                "Ask the converter maintainers to inspect this "
                "preprocessing operation. Changing the manifest "
                "does not resolve an unsupported operation."
            ),
            subject=subject,
            evidence=(
                dict(
                    asset=analyzer["asset"],
                    path=source.get("metadata_path"),
                    record=analyzer["id"],
                ),
            ),
            outcome="unsupported"
            if source.get("status") == "unsupported"
            else "unknown",
        )
        provenance.append(diagnostic)
    diagnostics.extend(provenance)
    findings = []
    for finding in plan["findings"]:
        code = finding["code"]
        message, expected, action = PLAN_CHECKS[code]
        observed = {
            k: v for k, v in finding.items() if k not in {"code", "severity"}
        }
        if (
            code == "acquisition_recording_mapping_unverified"
            and finding.get("sorting_recording") == "recording"
        ):
            message = (
                "The sorting output uses the generic recording label "
                "'recording', so this check could not verify which "
                "Open Ephys recording it belongs to."
            )
            action = (
                "Compare the retained sorting source and segment with "
                "the listed structure.oebin headers. If they identify "
                "the same recording, share that evidence with the "
                "converter maintainers."
            )
        reason = str(finding.get("reason", ""))
        timing_check, _, timing_error = reason.partition(": ")
        if (
            code == "continuous_input_unresolved"
            and timing_check == "lfp_timing_unverified"
        ):
            message = (
                f"{timing_error.rstrip('.')}. "
                "Continuous metrics require verified AP/LFP timing."
            )
            action = (
                "Check the AP and LFP timestamp arrays for gaps or jumps "
                "and verify that the streams cover the same interval."
            )
        if finding.get("analyzer_id"):
            observed.update(
                _analyzer_evidence(plan, inventory, finding["analyzer_id"])
            )
        if code == "segment_mapping_unverified":
            main = plan.get("main_recording") or {}
            observed.update(
                raw_segment_sample_counts=[
                    s["sample_count"] for s in main.get("segments", [])
                ],
                sorting_segment_sample_counts={
                    a["path"]: a.get("sample_counts")
                    for a in inventory.get("sortings", [])
                    if a["id"] in families
                },
            )
        if not observed:
            observed = dict(
                main_segment=plan.get("main_segment"),
                candidate_recordings=plan.get("main_candidates", []),
                sorting_families=plan.get("sorting_families", []),
            )
        findings.append(
            Diagnostic(
                code="conversion." + code,
                message=message,
                expected=expected,
                observed=observed,
                next_step=action,
                subject=subject,
                evidence=tuple(
                    dict(asset=r["asset"], path=r["path"], record=r["id"])
                    for r in plan.get("main_candidates", [])
                ),
                severity="warning"
                if code == "main_shanks_without_sorting"
                else "error",
                outcome="unknown"
                if finding["severity"] == "incomplete"
                else "failed",
            )
        )
    by_check = {d.code.split(".", 1)[1]: [d] for d in findings}
    by_check.update(input_inspection=inspection, source_provenance=provenance)
    for diagnostic in findings:
        causes = [
            cause
            for prerequisite in PLAN_PREREQUISITES.get(
                diagnostic.code.split(".", 1)[1], ()
            )
            for cause in by_check.get(prerequisite, [])
        ]
        diagnostics.append(
            diagnostic.updated(
                caused_by=tuple(d.id for d in causes),
                outcome="blocked" if causes else diagnostic.outcome,
                message=(
                    "This check could not be completed because "
                    "a prerequisite failed."
                    if causes
                    else diagnostic.message
                ),
            )
        )
    return list({d.id: d for d in diagnostics}.values())


def _analyzer_evidence(
    plan: dict[str, Any], inventory: dict[str, Any], analyzer_id: str
) -> dict[str, Any]:
    """Keep the actual sampling values alongside compatibility verdicts."""
    analyzer = next(a for a in inventory["sortings"] if a["id"] == analyzer_id)
    main = next(
        r
        for r in inventory["recordings"]
        if r["id"] == plan["main_recording"]["id"]
    )
    configs = {c["id"]: c for c in inventory["channel_configurations"]}
    return dict(
        sampling_frequencies_hz=dict(
            recorded=main["sampling_frequency"],
            sorting=analyzer["sampling_frequency"],
        ),
        segment_sample_counts=dict(
            recorded=[s["sample_count"] for s in main["segments"]],
            sorting=analyzer["sample_counts"],
        ),
        probe_serials={
            label: [
                p.get("serial")
                for p in configs[row["channel_configuration"]]["probes"]
            ]
            for label, row in (("recorded", main), ("sorting", analyzer))
        },
    )


def plan_report(plan: dict[str, Any]) -> DiagnosticReport:
    """Recover typed diagnostics from a saved plan without rerunning checks."""
    return DiagnosticReport(
        diagnostics=tuple(
            Diagnostic.model_validate(item)
            for item in plan.get("diagnostics", [])
        )
    )

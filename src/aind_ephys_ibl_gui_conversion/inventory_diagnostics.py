"""Explain declared recording coverage without claiming samples existed."""

from typing import Any

from aind_diagnostics import Diagnostic, DiagnosticReport


def _probe_header(header: dict[str, Any]) -> bool:
    """Recognize explicit electrode identifiers or legacy Neuropixels names."""
    return "neuropixels.electrode" in header.get(
        "channel_identifiers", []
    ) or ("Neuropix" in (header.get("stream") or ""))


def inventory_report(inventory: dict[str, Any]) -> DiagnosticReport:
    """Warn about unmatched probe declarations using existing observations.

    Stream-name mismatches can have the same appearance as absent data, so
    this report never infers that samples were acquired, lost, or dropped by
    conversion. It also does not map renamed streams across experiments.
    """
    missing = {
        f["record"]
        for f in inventory.get("findings", [])
        if f["code"] == "header_without_compressed_recording"
    }
    assets = {a["key"]: a for a in inventory["assets"]}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for header in inventory.get("recorded_streams", []):
        if header["id"] in missing and _probe_header(header):
            grouped.setdefault(header["asset"], []).append(header)
    diagnostics = []
    for asset, headers in sorted(grouped.items()):
        headers = sorted(headers, key=lambda h: h["id"])
        diagnostics.append(
            Diagnostic(
                code="inventory.declared_probe_streams_unavailable",
                severity="warning",
                outcome="unknown",
                message=(
                    "Acquisition headers declare probe streams with no "
                    "matching compressed recordings. Available data can "
                    "be converted, but recording coverage is unverified."
                ),
                expected=(
                    "Declared probe streams have matching input recordings "
                    "or an explanation for why data is unavailable."
                ),
                observed={
                    "unmatched_probe_declarations": len(headers),
                    "experiments": sorted({h["experiment"] for h in headers}),
                    "declared_streams": sorted({h["stream"] for h in headers}),
                    "recorded_samples": (
                        "Not established by acquisition headers."
                    ),
                },
                next_step=(
                    "Check the original acquisition files, stream names and "
                    "upstream transformation logs. Headers declare configured "
                    "streams; they do not prove samples were recorded. "
                    "Unavailable recordings cannot contribute channels or QC "
                    "to the alignment package."
                ),
                subject={"asset": assets.get(asset, {}).get("name") or asset},
                evidence=tuple(
                    dict(
                        asset=asset,
                        path=h["metadata_path"],
                        record=h["id"],
                        experiment=h["experiment"],
                        stream=h["stream"],
                    )
                    for h in headers
                ),
            )
        )
    return DiagnosticReport(
        diagnostics=tuple(diagnostics),
        facts={
            "recording_coverage": "unverified",
            "recording_coverage_summary": (
                "UNVERIFIED: declared probe streams have no matching "
                "compressed recordings."
            ),
        }
        if diagnostics
        else {},
    )


def attach_inventory_report(inventory: dict[str, Any]) -> None:
    """Save nonempty reports, keeping older complete inventories unchanged."""
    report = inventory_report(inventory)
    if report.diagnostics:
        inventory["diagnostic_report"] = report.to_dict()
    else:
        inventory.pop("diagnostic_report", None)

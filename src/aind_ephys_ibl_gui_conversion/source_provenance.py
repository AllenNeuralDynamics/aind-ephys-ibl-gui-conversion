"""Inspect retained SpikeInterface source descriptions as plain JSON."""

from __future__ import annotations

from typing import Any

# These wrappers preserve segment membership and sample counts. Unknown or
# time-changing operations must not silently acquire that interpretation.
_PRESERVE_SEGMENTS = {
    "ChannelSliceRecording",
    "CommonReferenceRecording",
    "HighpassFilterRecording",
    "BandpassFilterRecording",
    "PhaseShiftRecording",
    "ScaleRecording",
    "WhitenRecording",
    "CenterRecording",
    "UnsignedToSignedRecording",
    "AstypeRecording",
    "InterpolateMotionRecording",
    "RemoveArtifactsRecording",
    "SilencedPeriodsRecording",
    "DetectAndRemoveBadChannelsRecording",
}


def parse_preprocessing_source(document: dict[str, Any]) -> dict[str, Any]:
    """Resolve a source and compose explicit segment selections."""
    node = document
    selection: list[int] | None = None
    for _ in range(100):
        if not isinstance(node, dict):
            return {"status": "invalid", "reason": "recording_not_object"}
        name = str(node.get("class", "")).rsplit(".", 1)[-1]
        kwargs = node.get("kwargs")
        if not isinstance(kwargs, dict):
            return {"status": "invalid", "reason": "missing_recording_kwargs"}
        if name == "ZarrRecordingExtractor":
            folder = kwargs.get("folder_path") or kwargs.get("zarr_path")
            if not isinstance(folder, str) or not folder:
                return {"status": "invalid", "reason": "missing_zarr_path"}
            return {
                "status": "observed",
                "folder_path": folder,
                "segment_indices": selection,
            }
        if name == "OpenEphysBinaryRecordingExtractor":
            return _open_ephys_source(kwargs, selection)
        if name == "SelectSegmentRecording":
            indices = kwargs.get("segment_indices")
            if (
                not isinstance(indices, list)
                or not indices
                or any(type(i) is not int or i < 0 for i in indices)
            ):
                return {
                    "status": "invalid",
                    "reason": "invalid_segment_indices",
                }
            if selection is not None:
                if any(i >= len(indices) for i in selection):
                    return {
                        "status": "invalid",
                        "reason": "segment_out_of_range",
                    }
                selection = [indices[i] for i in selection]
            else:
                selection = indices
        elif name not in _PRESERVE_SEGMENTS:
            return {
                "status": "unsupported",
                "reason": "unsupported_wrapper",
                "class": name,
            }
        parents = [
            kwargs[key]
            for key in ("recording", "parent_recording")
            if key in kwargs
        ]
        if len(parents) != 1:
            return {
                "status": "invalid",
                "reason": "recording_parent_unresolved",
            }
        node = parents[0]
    return {"status": "invalid", "reason": "recording_chain_too_deep"}


def _open_ephys_source(
    kwargs: dict[str, Any], selection: list[int] | None
) -> dict[str, Any]:
    """Keep the native reader's stream and experiment selection."""
    folder = kwargs.get("folder_path")
    stream = kwargs.get("stream_name")
    experiment = kwargs.get("experiment_name")
    if (
        not isinstance(folder, str)
        or not folder
        or not isinstance(stream, str)
        or not stream
    ):
        return {"status": "invalid", "reason": "missing_open_ephys_source"}
    if experiment is None and kwargs.get("block_index") != 0:
        return {
            "status": "unsupported",
            "reason": "open_ephys_experiment_unresolved",
            "class": "OpenEphysBinaryRecordingExtractor",
        }
    return {
        "status": "observed",
        "format": "open_ephys",
        "folder_path": folder,
        "stream": stream,
        "experiment": experiment,
        "segment_indices": selection,
    }


def source_matches(
    source: dict[str, Any],
    recording: dict[str, Any],
    asset: dict[str, Any],
    *,
    sole_input: bool = False,
) -> bool | None:
    """Compare a producer path to an inventoried source and asset boundary."""
    if source.get("status") != "observed":
        return False if source.get("status") == "invalid" else None
    folder = source["folder_path"].replace("\\", "/").rstrip("/")
    names = {asset.get("name"), asset["key"], *(asset.get("aliases") or [])}
    path = recording["path"]
    if source.get("format") == "open_ephys":
        if (
            recording.get("format") != "open_ephys"
            or source["stream"] != recording["stream"]
            or (source["experiment"] or "experiment1")
            != recording["experiment"]
        ):
            return False
        # The sorter mounts its single declared input as data/ecephys.
        if (
            sole_input
            and folder == "../data/ecephys/ecephys"
            and path == "ecephys"
        ):
            return True
    elif recording.get("format") == "open_ephys":
        return False
    # Require the asset boundary as well as the complete Zarr path. A matching
    # basename in a different acquisition is not source evidence.
    candidates = [
        name if path == "." else f"{name}/{path}"
        for name in names
        if isinstance(name, str) and name
    ]
    return any(
        folder == name or folder.endswith(f"/{name}") for name in candidates
    )

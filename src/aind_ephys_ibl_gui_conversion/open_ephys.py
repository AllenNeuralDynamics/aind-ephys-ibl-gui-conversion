"""Observe native Open Ephys recordings without reading traces."""

from __future__ import annotations

import math
import re
import struct
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import probeinterface
from numpy.lib import format as npy_format

from aind_ephys_ibl_gui_conversion.inventory import (
    MetadataStore,
    _error_evidence,
    _finding,
    _geometry,
    _headers,
    _id,
    observe_recording_timing,
)
from aind_ephys_ibl_gui_conversion.recording_timing import (
    timestamp_sample_indices,
)


def _stream_folder(header_path: str, stream: str) -> PurePosixPath:
    """Resolve the continuous stream within its acquisition segment."""
    return (
        PurePosixPath(header_path).parent
        / "continuous"
        / stream.split("#", 1)[1]
    )


def _timestamp_values(
    store: MetadataStore, path: str, count: int
) -> list[list[int | float]]:
    """Read the NPY header and five float64 values through byte ranges."""
    size = store.file_size(path)
    prefix = store.read_bytes(path, offset=0, size=12)
    version = npy_format.read_magic(BytesIO(prefix))
    if version == (1, 0):
        length_size = 2
        read_header = npy_format.read_array_header_1_0
    elif version == (2, 0):
        length_size = 4
        read_header = npy_format.read_array_header_2_0
    else:
        raise ValueError("Unsupported Open Ephys timestamp NPY version")
    length_bytes = prefix[8 : 8 + length_size]
    length = int.from_bytes(length_bytes, "little")
    if len(length_bytes) != length_size or not 0 < length <= 10_000:
        raise ValueError("Invalid Open Ephys timestamp NPY header length")
    header_end = 8 + length_size + length
    header = store.read_bytes(path, offset=8 + length_size, size=length)
    shape, _, dtype = read_header(BytesIO(length_bytes + header))
    if (
        shape != (count,)
        or count < 2
        or dtype.str not in {"<f8", ">f8"}
        or size != header_end + 8 * count
    ):
        raise ValueError(
            "Open Ephys timestamps disagree with the trace layout"
        )
    samples: list[list[int | float]] = []
    for index in timestamp_sample_indices(count):
        data = store.read_bytes(path, offset=header_end + 8 * index, size=8)
        (timestamp,) = struct.unpack(dtype.str[0] + "d", data)
        if not math.isfinite(timestamp):
            raise ValueError("Nonfinite Open Ephys timestamp")
        samples.append([index, timestamp])
    return samples


def observe_open_ephys_timing(
    store: MetadataStore, stream: str, segment: dict[str, Any]
) -> dict[str, Any]:
    """Observe timestamp arrays selected by the native Open Ephys reader."""
    folder = _stream_folder(segment["metadata_path"], stream)
    path = (folder / "synchronized_timestamps.npy").as_posix()
    try:
        try:
            store.file_size((folder / "sample_numbers.npy").as_posix())
        except FileNotFoundError:
            pass
        else:
            path = (folder / "timestamps.npy").as_posix()
        samples = _timestamp_values(store, path, segment["sample_count"])
    except FileNotFoundError:
        return dict(
            status="unavailable",
            reason="open_ephys_timestamps_absent",
            path=path,
        )
    except (ValueError, OSError, EOFError, struct.error) as exc:
        return dict(status="invalid", reason=type(exc).__name__, path=path)
    return dict(
        status="observed",
        representation="explicit_vector",
        path=path,
        samples=samples,
    )


def _native_recording(
    store: MetadataStore,
    base: str,
    headers: list[dict[str, Any]],
    inventory: dict[str, Any],
) -> None:
    """Record the source geometry and sizes in Open Ephys segment order."""
    first = headers[0]
    asset = first["asset"]
    experiment = first["experiment"]
    stream = first["stream"]
    node, stream_name = stream.split("#", 1)
    experiment_number = int(experiment.removeprefix("experiment"))
    settings_name = (
        "settings.xml"
        if experiment_number == 1
        else f"settings_{experiment_number}.xml"
    )
    settings = (PurePosixPath(base) / node / settings_name).as_posix()
    xml = store.read_chunk(settings)
    with TemporaryDirectory() as scratch:
        local_settings = Path(scratch) / settings_name
        local_settings.write_bytes(xml)
        probe = probeinterface.read_openephys_neuropixels(
            local_settings, stream_name=stream_name
        )
    count = probe.get_contact_count()
    rate = first["sampling_frequency"]
    if not isinstance(rate, (int, float)) or not rate > 0 or count <= 0:
        raise ValueError("Missing Open Ephys sample rate or probe geometry")
    if len({header["metadata_path"] for header in headers}) != len(headers):
        raise ValueError("Duplicate Open Ephys stream in a recording header")
    segments = []
    recording = dict(format="open_ephys", stream=stream)
    for index, header in enumerate(headers):
        if (
            header["channel_count"] != count
            or header["sampling_frequency"] != rate
        ):
            raise ValueError(
                "Open Ephys stream metadata changes between segments"
            )
        traces = (
            _stream_folder(header["metadata_path"], stream) / "continuous.dat"
        ).as_posix()
        size = store.file_size(traces)
        samples, remainder = divmod(size, 2 * count)
        if remainder or samples <= 0:
            raise ValueError("Invalid Open Ephys continuous.dat size")
        segment = dict(
            index=index,
            metadata_path=header["metadata_path"],
            sample_count=samples,
            channel_count=count,
        )
        if stream.endswith(("-AP", "-LFP")):
            segment["timing"] = observe_recording_timing(
                store, recording, segment
            )
        segments.append(segment)
    inventory["recordings"].append(
        dict(
            id=_id(asset, base, f"open_ephys:{experiment}:{stream}"),
            asset=asset,
            path=base,
            format="open_ephys",
            experiment=experiment,
            stream=stream,
            identity_evidence="open_ephys_header",
            sampling_frequency=rate,
            segments=segments,
            declared_segment_count=len(segments),
            channel_configuration=_geometry(
                inventory,
                asset,
                settings,
                {"probes": [probe.to_dict(array_as_list=True)]},
                None,
                identity=stream,
            ),
            acquisition_role=None,
        )
    )


def observe_open_ephys(
    store: MetadataStore,
    base: str,
    inventory: dict[str, Any],
    asset: str,
    nodes: list[str],
) -> None:
    """Inventory native Neuropixels streams by header identity."""
    start = len(inventory["recorded_streams"])
    _headers(store, base, inventory, asset, nodes)
    groups = defaultdict(list)
    for header in inventory["recorded_streams"][start:]:
        if (
            "neuropixels.electrode" in header["channel_identifiers"]
            and re.fullmatch(r"experiment[1-9]\d*", header["experiment"])
            and re.fullmatch(r"recording[1-9]\d*", header["recording"])
        ):
            groups[header["experiment"], header["stream"]].append(header)
    if not groups:
        _finding(inventory, "native_neuropixels_stream_absent", asset, base)
    for headers in groups.values():
        headers.sort(
            key=lambda h: int(h["recording"].removeprefix("recording"))
        )
        try:
            _native_recording(store, base, headers, inventory)
        except Exception as exc:
            _finding(
                inventory,
                "record_scan_incomplete",
                asset,
                headers[0]["metadata_path"],
                detail=type(exc).__name__,
                error=_error_evidence(exc),
            )

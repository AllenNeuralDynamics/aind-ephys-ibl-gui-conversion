"""Extract spike data from sorting results."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aind_ephys_ibl_gui_conversion.planned_extraction import (
        PlannedExtraction,
    )

import numcodecs.pickles
import numpy as np
import pandas as pd
import spikeinterface as si
import spikeinterface.extractors as se

from aind_ephys_ibl_gui_conversion.recording_utils import (
    _stream_matches,
    _stream_to_probe_name,
)

logger = logging.getLogger(__name__)


def _find_analyzer_folder(
    postprocessed_folder: Path,
    stream_name: str,
    shank_index: int | None = None,
) -> Path | None:
    """Locate a sorting-analyzer folder for a stream (and optional shank).

    The recording index in the folder name is not fixed: some sessions
    produce ``recording1`` while others omit the number entirely. This
    globs for any matching folder rather than assuming ``recording1``.

    Parameters
    ----------
    postprocessed_folder : Path
        The ``postprocessed`` directory to search.
    stream_name : str
        Open Ephys stream name to match.
    shank_index : int or None
        If given, match the ``group<shank_index>`` suffix (multi-shank).

    Returns
    -------
    Path or None
        The matching folder, or ``None`` if nothing was found.
    """
    suffix = f"_group{shank_index}" if shank_index is not None else ""
    patterns = (
        f"experiment*_{stream_name}_recording*{suffix}.zarr",
        f"experiment*_{stream_name}_recording*{suffix}",
        f"experiment*_{stream_name}{suffix}.zarr",
        f"experiment*_{stream_name}{suffix}",
    )
    for pattern in patterns:
        matches = sorted(
            m
            for m in postprocessed_folder.glob(pattern)
            # Guard against a shankless pattern matching a group folder.
            if shank_index is not None or "_group" not in m.name
        )
        if matches:
            return matches[0]
    return None


@contextmanager
def _allow_pickle_decode() -> Iterator[None]:
    """Let numcodecs decode Pickle-encoded arrays inside this block only.

    Zarr analyzers ``numcodecs.Pickle``-encode extension data that is not an
    array, dict, list or dataframe, and recording or sorting provenance that is
    not JSON-serializable; numcodecs >= 0.15.2 refuses to decode it without an
    opt-in. Scoping it keeps every other zarr read guarded.
    """
    previous = getattr(numcodecs.pickles, "ALLOW_UNSAFE_PICKLE_DECODE", False)
    numcodecs.pickles.ALLOW_UNSAFE_PICKLE_DECODE = True
    try:
        yield
    finally:
        numcodecs.pickles.ALLOW_UNSAFE_PICKLE_DECODE = previous


def _load_analyzer(analyzer_folder: Path):
    """Load a sorting analyzer, falling back to the waveforms loader.

    Parameters
    ----------
    analyzer_folder : Path
        Path to the analyzer/waveforms folder.

    Returns
    -------
    The loaded sorting analyzer.

    Notes
    -----
    The analyzers come from our own sorting pipeline, so their pickled
    extension data is trusted. Extensions load eagerly here, so no Pickle
    decode happens after this returns.
    """
    with _allow_pickle_decode():
        if analyzer_folder.suffix == ".zarr":
            analyzer = si.load_sorting_analyzer(analyzer_folder)
        else:
            analyzer = si.load_sorting_analyzer_or_waveforms(analyzer_folder)
    return analyzer


def _sorting_labels(sorting: si.BaseSorting) -> dict[str, np.ndarray]:
    """Read QC and classification properties with explicit precedence."""
    labels = {}
    keys = sorting.get_property_keys()
    for column, alternatives in (
        ("default_qc", ("default_qc",)),
        ("unitrefine_label", ("decoder_label", "unitrefine_label")),
    ):
        for key in alternatives:
            if key in keys:
                labels[column] = sorting.get_property(key)
                break
    return labels


def _quality_metrics_with_labels(analyzer, curated_path: Path) -> pd.DataFrame:
    """Add labels, optionally falling back to a matching curated sorting.

    Analyzer properties take precedence. Missing curated folders leave labels
    absent, as in the original converter. Existing but incompatible curated
    data raises rather than attaching labels to the wrong units.
    """
    metrics = analyzer.get_extension("quality_metrics").get_data().copy()
    labels = _sorting_labels(analyzer.sorting)
    if len(labels) < 2 and curated_path.exists():
        curated = si.load(curated_path)
        if not np.array_equal(curated.unit_ids, analyzer.unit_ids):
            raise ValueError(
                f"Curated and analyzer unit IDs do not match: {curated_path}"
            )
        for column, values in _sorting_labels(curated).items():
            labels.setdefault(column, values)
    metrics.index.name = "cluster_id"
    metrics["cluster_id.1"] = metrics.index.values
    for column, values in labels.items():
        metrics[column] = pd.Series(values, index=analyzer.unit_ids)
    return metrics


def extract_spikes(  # noqa: C901
    sorting_folder: Path,
    results_folder: Path,
    stream_to_use: str | None = None,
    min_duration_secs: int = 300,
    session_folder: Path | None = None,
    execution: PlannedExtraction | None = None,
):
    """Extract spike data from a sorting folder.

    Parameters
    ----------
    sorting_folder : Path
        Path to the sorted spike data folder.
    results_folder : Path
        Path where extracted spike data will be saved.
    stream_to_use : str or None
        If provided, only process this stream. Accepts either the full
        Open Ephys stream name or the probe/collection token (e.g.
        ``"ProbeA"``); the token also selects the paired LFP stream.
    min_duration_secs : int
        Minimum duration (seconds) for spike extraction.
    execution : PlannedExtraction or None
        Prevalidated saved decisions and mounted inputs; bypasses discovery.
    session_folder : Path or None
        Raw session folder holding ``ecephys_clipped``/``ecephys_compressed``,
        used to enumerate the recording's streams. When ``None`` it is derived
        from ``sorting_folder`` by stripping the ``_sorted`` suffix (the legacy
        sibling-of-sorted layout). Pass it explicitly when raw and sorted are
        not siblings -- e.g. mounted under fixed pipeline slots -- so the raw
        session is located by name/content instead of a path assumption.
    """
    if execution is not None:
        from aind_ephys_ibl_gui_conversion.planned_spikes import (
            extract_planned_spikes,
        )

        execution.check_request(stream_to_use)
        return extract_planned_spikes(execution)

    if session_folder is None:
        session_folder = Path(str(sorting_folder).split("_sorted")[0])

    ecephys_folder = session_folder / "ecephys_clipped"
    if ecephys_folder.is_dir():
        ecephys_compressed_folder = session_folder / "ecephys_compressed"
    else:
        ecephys_folder = session_folder / "ecephys" / "ecephys_clipped"
        ecephys_compressed_folder = (
            session_folder / "ecephys" / "ecephys_compressed"
        )
    print(f"ecephys folder: {ecephys_folder}")
    print(f"ecephys compressed folder: {ecephys_compressed_folder}")

    postprocessed_folder = sorting_folder / "postprocessed"
    curated_folder = sorting_folder / "curated"

    stream_names, stream_ids = se.get_neo_streams(
        "openephysbinary", ecephys_folder
    )

    neuropix_streams = [s for s in stream_names if "Neuropix" in s]
    probe_names = [_stream_to_probe_name(s) for s in neuropix_streams]

    if stream_to_use is not None:
        logger.debug(
            "Stream name provided as parameter. Will only process "
            f"{stream_to_use}"
        )

    for idx, stream_name in enumerate(neuropix_streams):
        if not _stream_matches(stream_name, stream_to_use):
            continue

        analyzer_mappings = []
        curated_paths = []
        num_shanks = 0
        shank_glob = tuple(postprocessed_folder.glob(f"*{stream_name}*group*"))
        if shank_glob:
            num_shanks = len(shank_glob)

        print("Number of shanks", num_shanks)

        if "-LFP" in stream_name:
            continue

        print(stream_name)

        probe_name = probe_names[idx]

        output_folder = Path(results_folder) / probe_name

        if not output_folder.is_dir():
            output_folder.mkdir()

        print("Loading sorting analyzer...")
        if num_shanks > 1:
            for shank_index in range(num_shanks):
                analyzer_folder = _find_analyzer_folder(
                    postprocessed_folder,
                    stream_name,
                    shank_index=shank_index,
                )
                if analyzer_folder is None:
                    with open(output_folder / "sorting_error.txt", "w") as f:
                        f.write(
                            "No postprocessed sorting "
                            f"output found for {probe_name}"
                        )
                    continue

                analyzer = _load_analyzer(analyzer_folder)

                if analyzer.get_total_duration() < min_duration_secs:
                    continue

                analyzer_mappings.append(analyzer)
                curated_paths.append(curated_folder / analyzer_folder.name)
        else:
            analyzer_folder = _find_analyzer_folder(
                postprocessed_folder, stream_name
            )
            if analyzer_folder is None:
                with open(output_folder / "sorting_error.txt", "w") as f:
                    f.write(
                        "No postprocessed sorting output "
                        f"found for {probe_name}"
                    )
                continue

            analyzer = _load_analyzer(analyzer_folder)
            analyzer_mappings.append(analyzer)
            curated_paths.append(curated_folder / analyzer_folder.name)

        print("Converting data...")

        spike_depths = []
        clusters = []
        spike_samples = []
        amps = []
        shank_indices = []
        cluster_channels = []
        unit_shank_indices = []
        cluster_peak_to_trough = []
        cluster_waveforms = []

        quality_metrics = []

        for index, analyzer in enumerate(analyzer_mappings):
            sampling_frequency = analyzer.sampling_frequency

            spike_vector = analyzer.sorting.to_spike_vector()
            current_spike_times = spike_vector["sample_index"]
            # Already a 0-based index into analyzer.unit_ids, in the same
            # order used below -- no separate cluster-id remapping needed.
            current_clusters = spike_vector["unit_index"]

            spike_amplitudes = analyzer.get_extension(
                "spike_amplitudes"
            ).get_data()

            spike_locations = analyzer.get_extension(
                "spike_locations"
            ).get_data()
            template_ext = analyzer.get_extension("templates")
            templates = template_ext.get_templates()

            for unit_idx, unit_id in enumerate(analyzer.unit_ids):
                waveform = templates[unit_idx, :, :]
                peak_channel = np.argmax(
                    np.max(waveform, 0) - np.min(waveform, 0)
                )
                peak_waveform = waveform[:, peak_channel]
                peak_to_trough = (
                    np.argmax(peak_waveform) - np.argmin(peak_waveform)
                ) / sampling_frequency
                cluster_channels.append(peak_channel)
                unit_shank_indices.append(index)
                cluster_peak_to_trough.append(peak_to_trough)
                cluster_waveforms.append(waveform)

            clusters.append(current_clusters.astype("uint32"))

            for cluster in current_clusters:
                shank_indices.append(index)

            spike_samples.append(current_spike_times / sampling_frequency)
            amps.append(spike_amplitudes)
            spike_depths.append(spike_locations["y"])

            quality_metrics.append(
                _quality_metrics_with_labels(analyzer, curated_paths[index])
            )

        if len(analyzer_mappings) == 1:
            spike_clusters = np.squeeze(clusters[0])
            spike_times = np.squeeze(spike_samples[0]).astype("float64")
            spike_amps = np.squeeze(-amps[0]).astype("float64")
            spike_depths_array = spike_depths[0]
            quality_metrics_df = quality_metrics[0]
        else:
            spike_clusters = np.squeeze(np.concatenate(clusters))
            spike_times = np.squeeze(np.concatenate(spike_samples)).astype(
                "float64"
            )
            spike_amps = np.squeeze(-np.concatenate(amps)).astype("float64")
            spike_depths_array = np.concatenate(spike_depths)
            quality_metrics_df = pd.concat(quality_metrics)

        np.save(output_folder / "spikes.clusters.npy", spike_clusters)
        np.save(output_folder / "spikes.times.npy", spike_times)
        np.save(output_folder / "spikes.amps.npy", spike_amps)
        np.save(output_folder / "spikes.depths.npy", spike_depths_array)
        np.save(
            output_folder / "clusters.peakToTrough.npy",
            cluster_peak_to_trough,
        )
        np.save(
            output_folder / "clusters.channels.npy",
            cluster_channels,
        )
        assert len(spike_clusters) == len(shank_indices)
        assert len(cluster_channels) == len(unit_shank_indices)
        np.save(output_folder / "spike_shank_indices.npy", shank_indices)
        np.save(
            output_folder / "unit_shank_indices.npy",
            unit_shank_indices,
        )

        min_num_channels_waveforms = min(
            [w.shape[1] for w in cluster_waveforms]
        )
        waveforms = [
            w[:, :min_num_channels_waveforms] for w in cluster_waveforms
        ]
        np.save(
            output_folder / "clusters.waveforms.npy",
            np.array(waveforms),
        )
        quality_metrics_df.to_csv(output_folder / "clusters.metrics.csv")

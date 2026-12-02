"""I/O helpers for loading recordings and saving ephys metrics."""

import dataclasses
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import spikeinterface as si

from aind_ephys_ibl_gui_conversion.channel_metadata import (
    build_channel_table,
)
from aind_ephys_ibl_gui_conversion.coherence_policy import (
    coherence_block_status,
)
from aind_ephys_ibl_gui_conversion.metric_context import metadata_array
from aind_ephys_ibl_gui_conversion.metric_extensions import (
    MetricBlockResult,
    StreamContext,
    WindowMetric,
    validate_metrics,
)
from aind_ephys_ibl_gui_conversion.metrics import (
    COHERENCE_BANDS,
    CoherenceBlockSource,
    _assemble_blockwise_coherence,
    _build_channel_maps,
    _build_row_channels_metadata,
    _compute_all_metrics,
    block_source,
)
from aind_ephys_ibl_gui_conversion.recording_utils import (
    _stream_matches,
    _stream_to_probe_name,
    get_largest_segment_recordings,
)
from aind_ephys_ibl_gui_conversion.types import (
    BlockMetrics,
    ChannelTable,
    ExperimentBlock,
    ProbeStream,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Recording loading
# ---------------------------------------------------------------------------

_EXPERIMENT_ZARR = re.compile(r"experiment(\d+)_(.+)\.zarr")


def _experiment_numbers(
    ecephys_compressed_folder: Path, stream_name: str, num_blocks: int
) -> list[int]:
    """Return the Open Ephys experiment numbers of one stream, ascending.

    Experiments deleted before upload leave gaps (e.g. ``experiment2`` and
    ``experiment3`` only), so block ``i`` is the ``i``-th experiment on disk,
    not ``experiment{i + 1}``. Ascending order matches neo's block order.
    """
    numbers = sorted(
        int(m.group(1))
        for path in Path(ecephys_compressed_folder).iterdir()
        if (m := _EXPERIMENT_ZARR.fullmatch(path.name))
        and m.group(2) == stream_name
    )
    if len(numbers) != num_blocks:
        raise FileNotFoundError(
            f"Expected {num_blocks} experiment zarr(s) for stream "
            f"{stream_name!r} in {ecephys_compressed_folder}, found "
            f"{len(numbers)}: experiment numbers {numbers}"
        )
    return numbers


def load_probe_streams(
    neuropix_streams: list[str],
    num_blocks: int,
    ecephys_compressed_folder: Path,
    results_folder: Path,
    stream_to_use: str | None = None,
    main_recording_min_secs: int = 600,
    block_source: Literal["main", "surface"] | None = None,
) -> list[ProbeStream]:
    """Load raw (unfiltered) recordings into ProbeStream objects.

    For Neuropixels 1.0 probes (stream name contains "AP"), also
    loads the corresponding LFP stream.

    Parameters
    ----------
    neuropix_streams : list[str]
        Stream names (LFP streams are skipped).
    num_blocks : int
        Number of experiment blocks.
    ecephys_compressed_folder : Path
        Path to compressed zarr recordings.
    results_folder : Path
        Base path for output folders.
    stream_to_use : str or None
        If provided, only process this stream.
    main_recording_min_secs : int
        Minimum duration to classify as main (vs surface).
    block_source : {"main", "surface"} or None
        Provenance for every block loaded from this asset. ``None`` preserves
        duration-based classification for compatibility.

    Returns
    -------
    list[ProbeStream]
        One ProbeStream per stream, each containing ExperimentBlocks.
    """
    # Filter to streams we care about
    ap_streams = [
        s
        for s in neuropix_streams
        if "LFP" not in s and _stream_matches(s, stream_to_use)
    ]

    experiment_numbers = {
        stream_name: _experiment_numbers(
            ecephys_compressed_folder, stream_name, num_blocks
        )
        for stream_name in ap_streams
    }

    # Build list of all zarr paths to load in parallel
    load_items = []
    for stream_name in ap_streams:
        is_1_0 = "AP" in stream_name
        for block_index in range(num_blocks):
            load_items.append(
                (stream_name, block_index, False)  # AP/wideband
            )
            if is_1_0:
                load_items.append(
                    (stream_name, block_index, True)  # LFP
                )

    def _load_one(item):
        """Load one zarr recording's metadata."""
        stream_name, block_index, is_lfp = item
        experiment = experiment_numbers[stream_name][block_index]
        if is_lfp:
            lfp_stream_name = stream_name.replace("AP", "LFP")
            zarr_path = (
                ecephys_compressed_folder
                / f"experiment{experiment}_{lfp_stream_name}.zarr"
            )
        else:
            zarr_path = (
                ecephys_compressed_folder
                / f"experiment{experiment}_{stream_name}.zarr"
            )
        if is_lfp and not zarr_path.exists():
            return item, None
        try:
            rec = si.read_zarr(zarr_path)
        except Exception:
            logger.debug(
                "Failed to load zarr: %s",
                zarr_path,
                exc_info=True,
                extra={
                    "event": "recording.load_failed",
                    "path": str(zarr_path),
                },
            )
            raise
        # Multi-segment recordings (e.g. an experiment with multiple
        # acquisition starts/stops) must be reduced to a single segment
        # before any segment-agnostic call like get_duration(). For
        # alignment we keep the largest segment.
        if rec.get_num_segments() > 1:
            (rec,) = get_largest_segment_recordings([rec])
            logger.info(
                f"[FFT] Multi-segment recording {zarr_path.name} "
                "reduced to largest segment"
            )
        rec.reset_times()
        return item, rec

    # Load all zarr metadata in parallel
    loaded = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for item, rec in pool.map(_load_one, load_items):
            loaded[item] = rec

    # Build ProbeStream objects
    results_folder = Path(results_folder)
    probe_streams: list[ProbeStream] = []

    for stream_name in ap_streams:
        is_1_0 = "AP" in stream_name
        probe_name = _stream_to_probe_name(stream_name)
        blocks: list[ExperimentBlock] = []

        for block_index in range(num_blocks):
            rec = loaded[(stream_name, block_index, False)]
            logger.debug(
                f"[FFT] Loaded stream {stream_name} "
                f"block {block_index}: "
                f"{rec.get_duration():.1f}s, "
                f"{rec.get_num_channels()} channels"
            )

            lfp_rec = None
            if is_1_0:
                lfp_rec = loaded.get((stream_name, block_index, True))
                if lfp_rec is not None:
                    logger.debug(
                        f"[FFT] Loaded 1.0 LFP stream "
                        f"{stream_name.replace('AP', 'LFP')} "
                        f"block {block_index}: "
                        f"{lfp_rec.get_sampling_frequency():.0f} Hz, "
                        f"{lfp_rec.get_num_channels()} channels"
                    )

            blocks.append(
                ExperimentBlock(
                    recording=rec,
                    lfp_recording=lfp_rec,
                    block_index=block_index,
                    source=block_source,
                )
            )

        probe_streams.append(
            ProbeStream(
                stream_name=stream_name,
                probe_name=probe_name,
                blocks=blocks,
                output_folder=results_folder / probe_name,
            )
        )

    return probe_streams


# ---------------------------------------------------------------------------
# Output save helpers
# ---------------------------------------------------------------------------


def _save_rms(
    output_folder: Path,
    result: BlockMetrics,
    tag: str,
    row_map: np.ndarray,
    n_rows: int,
) -> None:
    """Save one block's RMS time series on canonical channel-table rows.

    ``row_map`` sends each block channel to its channel-table row. Rows this
    block did not record are ``NaN``: a block covers a subset of the probe's
    contacts, and 0 uV is a valid RMS reading for a dead channel, so the two
    have to stay distinguishable. Saving on canonical rows means consumers
    join by row position and block order carries no meaning.
    """
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsAP{tag}.rms.npy",
        _on_channel_table_rows(result.rms_ap, row_map, n_rows),
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsAP{tag}.timestamps.npy",
        result.timestamps,
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsLF{tag}.rms.npy",
        _on_channel_table_rows(result.rms_lfp, row_map, n_rows),
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsLF{tag}.timestamps.npy",
        result.timestamps,
    )


def _on_channel_table_rows(
    values: np.ndarray,
    row_map: np.ndarray,
    n_rows: int,
) -> np.ndarray:
    """Scatter block-local columns onto canonical rows, NaN elsewhere."""
    dense = np.full((values.shape[0], n_rows), np.nan, dtype=np.float32)
    dense[:, row_map[: values.shape[1]]] = values
    return dense


def _save_combined_rms_summary(
    output_folder: Path,
    results: list[BlockMetrics],
) -> None:
    """Save mean RMS per channel across all blocks.

    Produces a single value per unique channel position (no time
    axis).  Overlapping channels between blocks are combined by
    averaging power (RMS²), then taking the square root — the
    mathematically correct way to combine RMS estimates.
    """
    _, block_maps, n_unique = _build_channel_maps(results)

    ap_combined = np.zeros(n_unique, dtype=np.float64)
    lfp_combined = np.zeros(n_unique, dtype=np.float64)
    weight_sum = np.zeros(n_unique, dtype=np.float64)

    for r, ch_map in zip(results, block_maps):
        n_win = r.rms_ap.shape[0]
        # Per-block mean power (RMS² averaged over time), weighted
        # by n_windows to minimize variance of the combined estimate
        ap_power = np.mean(r.rms_ap**2, axis=0)
        lfp_power = np.mean(r.rms_lfp**2, axis=0)
        ap_combined[ch_map] += ap_power * n_win
        lfp_combined[ch_map] += lfp_power * n_win
        weight_sum[ch_map] += n_win

    # Weighted average power, then sqrt → RMS
    mask = weight_sum > 0
    ap_combined[mask] /= weight_sum[mask]
    lfp_combined[mask] /= weight_sum[mask]
    ap_rms = np.sqrt(ap_combined).astype(np.float32)
    lfp_rms = np.sqrt(lfp_combined).astype(np.float32)

    np.save(
        output_folder / "_iblqc_ephysTimeRmsAP.rms.npy",
        ap_rms[np.newaxis, :],
    )
    np.save(
        output_folder / "_iblqc_ephysTimeRmsAP.timestamps.npy",
        np.array([0.0]),
    )
    np.save(
        output_folder / "_iblqc_ephysTimeRmsLF.rms.npy",
        lfp_rms[np.newaxis, :],
    )
    np.save(
        output_folder / "_iblqc_ephysTimeRmsLF.timestamps.npy",
        np.array([0.0]),
    )


def _save_spectral_outputs(
    output_folder: Path,
    results: list[BlockMetrics],
    coherence_block_source: CoherenceBlockSource = "all",
) -> None:
    """Save PSD, correlation, and coherency from one or more blocks.

    Full correlation/coherency matrices are saved in channel-table order.
    Shank-suffixed files are compatibility views sliced from those full
    matrices using ``row_channels.json``.
    """
    omitted = (
        coherence_block_status(
            coherence_block_source, (block_source(r.block) for r in results)
        )
        == "omitted"
    )
    if len(results) > 1:
        assembled = _assemble_blockwise_coherence(
            results,
            coherence_block_source=coherence_block_source,
        )
        psd_power = assembled["psd_power"]
        psd_freqs = assembled["psd_freqs"]
        correlation = assembled["correlation"]
        coherency = assembled["coherency"]
        channel_blocks = assembled["channel_blocks"]
        row_channels = assembled["row_channels"]
    else:
        r = results[0]
        psd_power = r.psd_power
        psd_freqs = r.psd_freqs
        assembled = _assemble_blockwise_coherence(
            results,
            coherence_block_source=coherence_block_source,
        )
        correlation = assembled["correlation"]
        coherency = assembled["coherency"]
        channel_blocks = assembled["channel_blocks"] if omitted else None
        channel_table, block_maps, _ = _build_channel_maps(results)
        row_channels = _build_row_channels_metadata(
            results, block_maps, channel_table
        )

    np.save(
        output_folder / "_iblqc_ephysSpectralDensityLF.power.npy",
        psd_power,
    )
    np.save(
        output_folder / "_iblqc_ephysSpectralDensityLF.freqs.npy",
        psd_freqs,
    )

    band_corr_folder = output_folder / "band_corr"
    band_corr_folder.mkdir(exist_ok=True)
    if omitted:
        # A rerun must not leave old matrices pretending surface QC ran.
        bands = "|".join(re.escape(band) for band in COHERENCE_BANDS)
        owned_matrix = re.compile(
            rf"(?:{bands})(?:_shank\d+)?_(?:mean_corr|coherency)\.npy"
        )
        for stale in band_corr_folder.iterdir():
            if owned_matrix.fullmatch(stale.name):
                stale.unlink()
    _save_band_corr_matrices(
        band_corr_folder=band_corr_folder,
        correlation=correlation,
        coherency=coherency,
        row_channels=row_channels,
    )

    with open(band_corr_folder / "row_channels.json", "w") as f:
        json.dump(row_channels, f, indent=2)

    if channel_blocks is not None:
        with open(band_corr_folder / "channel_blocks.json", "w") as f:
            json.dump({"blocks": channel_blocks}, f, indent=2)


def _save_band_corr_matrices(
    band_corr_folder: Path,
    correlation: dict[str, np.ndarray],
    coherency: dict[str, np.ndarray],
    row_channels: dict,
) -> None:
    """Save full band matrices plus legacy per-shank compatibility views."""
    shanks = row_channels.get("shanks", {})

    for band_name, corr_mat in correlation.items():
        np.save(band_corr_folder / f"{band_name}_mean_corr.npy", corr_mat)
        for shank in shanks.values():
            rows = np.asarray(shank["rows"], dtype=np.int64)
            legacy_file_index = int(shank["legacy_file_index"])
            np.save(
                band_corr_folder
                / f"{band_name}_shank{legacy_file_index}_mean_corr.npy",
                corr_mat[np.ix_(rows, rows)],
            )

    for band_name, coh_mat in coherency.items():
        np.save(band_corr_folder / f"{band_name}_coherency.npy", coh_mat)
        for shank in shanks.values():
            rows = np.asarray(shank["rows"], dtype=np.int64)
            legacy_file_index = int(shank["legacy_file_index"])
            np.save(
                band_corr_folder
                / f"{band_name}_shank{legacy_file_index}_coherency.npy",
                coh_mat[np.ix_(rows, rows)],
            )


def _save_method_metadata(
    output_folder: Path,
    rms_window_interval: float,
    rms_window_duration: float,
    coherence_block_source: CoherenceBlockSource,
    coherence: dict | None = None,
) -> None:
    """Save method metadata for forward compatibility.

    The GUI and preprocessing manifest can use this to
    determine what kind of metrics are in the output files
    (e.g. coherence vs correlation).
    """
    metadata = {
        "method": "fft_coherence",
        "version": "1.1",
        "metrics": {
            "rms": "parseval_fft",
            "band_corr": "magnitude_squared_coherence",
            "psd": "welch_fft",
        },
        "parameters": {
            "rms_window_interval_s": rms_window_interval,
            "rms_window_duration_s": rms_window_duration,
            "cmr": True,
            "coherence_block_source": coherence_block_source,
        },
    }
    if coherence is not None:
        metadata["coherence"] = coherence
    path = output_folder / "_iblqc_metrics.method.json"
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)


def _save_channel_metadata(
    output_folder: Path,
    recordings: list[si.BaseRecording],
) -> None:
    """Save deduplicated channel locations, legacy indices, and shanks.

    When blocks have overlapping channels (same physical position),
    only one copy of each unique (x, y) location is saved.
    """
    channel_table, _ = build_channel_table(recordings)

    np.save(
        output_folder / "channels.localCoordinates.npy",
        channel_table.local_coordinates,
    )
    np.save(output_folder / "channels.rawInd.npy", channel_table.raw_ind)
    np.save(output_folder / "channels.contactId.npy", channel_table.contact_id)
    np.save(output_folder / "channels.shankInd.npy", channel_table.shank_ind)


def _assemble_and_save_stream(
    stream: ProbeStream,
    results: list[BlockMetrics],
    rms_window_interval: float,
    rms_window_duration: float,
    coherence_block_source: CoherenceBlockSource = "all",
    extra_metrics: tuple[WindowMetric, ...] = (),
) -> None:
    """Assemble block results and save all outputs for one stream.

    Handles partitioning main/surface results, saving combined and
    main RMS, spectral outputs, channel metadata, and method metadata.

    Parameters
    ----------
    stream : ProbeStream
        Probe stream with output folder and block info.
    results : list[BlockMetrics]
        Per-block metric results, in ``stream.blocks`` order. That order is
        load-bearing: the canonical channel table is built by first-seen
        order, once from ``stream.blocks`` here and once from *results* in
        ``_build_channel_maps``, so the two must agree for the saved
        ``channels.*.npy`` rows to match the matrices ``row_channels.json``
        indexes.
    rms_window_interval : float
        Window interval parameter (saved to method metadata).
    rms_window_duration : float
        Window duration parameter (saved to method metadata).
    extra_metrics : tuple[WindowMetric, ...]
        Optional adapters receiving all block results in stream block order.
    """
    output_folder = stream.output_folder
    output_folder.mkdir(parents=True, exist_ok=True)

    # Preserve an explicit main choice; legacy streams use the longest block.
    main_result = next(r for r in results if r.block is stream.main_block)

    # Canonical row map for the main block, so its RMS columns are saved on
    # channel-table rows rather than block-local ones.
    channel_table, block_maps, n_rows = _build_channel_maps(results)
    main_row_map = next(
        row_map
        for row_map, r in zip(block_maps, results, strict=True)
        if r is main_result
    )

    if stream.has_multiple_blocks:
        # Combined: probe summary RMS + coherence + channel metadata
        _save_combined_rms_summary(output_folder, results)
        _save_spectral_outputs(
            output_folder,
            results,
            coherence_block_source=coherence_block_source,
        )
        _save_channel_metadata(
            output_folder,
            [b.recording for b in stream.blocks],
        )

        # Main: full RMS time series (only main block channels)
        _save_rms(
            output_folder,
            main_result,
            tag="Main",
            row_map=main_row_map,
            n_rows=n_rows,
        )
    else:
        # No surface: single block, save everything
        _save_rms(
            output_folder,
            main_result,
            tag="",
            row_map=main_row_map,
            n_rows=n_rows,
        )
        _save_spectral_outputs(
            output_folder,
            [main_result],
            coherence_block_source=coherence_block_source,
        )
        _save_channel_metadata(output_folder, [main_result.block.recording])

    roles = sorted({block_source(r.block) for r in results})
    omitted = (
        coherence_block_status(coherence_block_source, roles) == "omitted"
    )
    _save_method_metadata(
        output_folder,
        rms_window_interval=rms_window_interval,
        rms_window_duration=rms_window_duration,
        coherence_block_source=coherence_block_source,
        coherence={
            "status": "omitted" if omitted else "computed",
            "available_block_roles": roles,
            "reason": "no_surface_blocks" if omitted else None,
        },
    )
    _save_extra_metrics(output_folder, channel_table, results, extra_metrics)


def _save_extra_metrics(
    output_folder: Path,
    channel_table: ChannelTable,
    results: list[BlockMetrics],
    metrics: tuple[WindowMetric, ...],
) -> None:
    """Pass owned block results to adapters once, in canonical stream order."""
    if not metrics:
        return
    validate_metrics(metrics)
    table = dataclasses.replace(
        channel_table,
        **{
            field.name: metadata_array(getattr(channel_table, field.name))
            for field in dataclasses.fields(channel_table)
        },
    )
    context = StreamContext(table)
    outputs = []
    for metric in metrics:
        blocks = []
        for result in results:
            if result.metric_context is None:
                raise ValueError(
                    "Metric output requires resolved block context"
                )
            blocks.append(
                MetricBlockResult(
                    result.metric_context, result.metric_results[metric.name]
                )
            )
        outputs.append((metric, metric.reduce(context, tuple(blocks))))
    for metric, output in outputs:
        metric.write(output_folder, output)


def process_stream_fft(
    block: ExperimentBlock,
    output_folder: Path,
    compute_coherence: bool = True,
    save_channel_metadata: bool = True,
    rms_window_interval: float = 30.0,
    rms_window_duration: float = 4.0,
    tag: str = "",
    extra_metrics: tuple[WindowMetric, ...] = (),
    **kwargs,
):
    """Compute all ephys QC metrics for one recording.

    Convenience wrapper around ``_compute_all_metrics`` that
    saves output files.  Used by tests; the main code path
    goes through ``_process_block`` in ``extract_continuous``.
    """
    output_folder.mkdir(parents=True, exist_ok=True)

    metrics = _compute_all_metrics(
        block,
        window_interval=rms_window_interval,
        window_duration=rms_window_duration,
        extra_metrics=extra_metrics,
    )

    np.save(
        output_folder / f"_iblqc_ephysTimeRmsAP{tag}.rms.npy",
        metrics.rms_ap,
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsAP{tag}.timestamps.npy",
        metrics.timestamps,
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsLF{tag}.rms.npy",
        metrics.rms_lfp,
    )
    np.save(
        output_folder / f"_iblqc_ephysTimeRmsLF{tag}.timestamps.npy",
        metrics.timestamps,
    )

    if compute_coherence:
        np.save(
            output_folder / f"_iblqc_ephysSpectralDensityLF{tag}.power.npy",
            metrics.psd_power,
        )
        np.save(
            output_folder / f"_iblqc_ephysSpectralDensityLF{tag}.freqs.npy",
            metrics.psd_freqs,
        )
        band_corr_folder = output_folder / "band_corr"
        band_corr_folder.mkdir(exist_ok=True)
        channel_table, block_maps, _ = _build_channel_maps([metrics])
        row_channels = _build_row_channels_metadata(
            [metrics], block_maps, channel_table
        )
        _save_band_corr_matrices(
            band_corr_folder=band_corr_folder,
            correlation=metrics.correlation,
            coherency=metrics.coherency,
            row_channels=row_channels,
        )
        with open(band_corr_folder / "row_channels.json", "w") as f:
            json.dump(row_channels, f, indent=2)

    if save_channel_metadata:
        _save_channel_metadata(output_folder, [block.recording])
    if extra_metrics:
        table, _ = build_channel_table([block.recording])
        _save_extra_metrics(output_folder, table, [metrics], extra_metrics)

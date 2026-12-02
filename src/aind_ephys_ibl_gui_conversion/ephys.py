"""
Functions to process ephys data
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aind_ephys_ibl_gui_conversion.planned_extraction import (
        PlannedExtraction,
    )

import scipy.fft

from aind_ephys_ibl_gui_conversion.activity import raw_activity
from aind_ephys_ibl_gui_conversion.coherence_policy import (
    coherence_block_status,
)
from aind_ephys_ibl_gui_conversion.io import (
    _assemble_and_save_stream,
    _save_channel_metadata,
    _save_method_metadata,
    _save_rms,
    _save_spectral_outputs,
    load_probe_streams,
    process_stream_fft,
)
from aind_ephys_ibl_gui_conversion.metric_extensions import (
    WindowMetric,
    validate_metrics,
)
from aind_ephys_ibl_gui_conversion.metrics import (
    COHERENCE_BANDS,
    CoherenceBlockSource,
    _assemble_blockwise_coherence,
    _compute_all_metrics,
    _parseval_rms,
    block_source,
)
from aind_ephys_ibl_gui_conversion.recording_utils import (
    _merge_separate_asset_recording_dicts,
    _stream_to_probe_name,
    get_ecephys_stream_names,
    get_largest_segment_recordings,
    get_main_recording_from_list,
    merge_probe_streams,
)
from aind_ephys_ibl_gui_conversion.spikes import extract_spikes
from aind_ephys_ibl_gui_conversion.types import (
    BlockMetrics,
    ExperimentBlock,
    ProbeStream,
)

logger = logging.getLogger(__name__)

# Re-export for backward API compatibility
__all__ = [
    "extract_continuous",
    "extract_spikes",
    # re-exported from recording_utils
    "_merge_separate_asset_recording_dicts",
    "_stream_to_probe_name",
    "get_ecephys_stream_names",
    "get_largest_segment_recordings",
    "get_main_recording_from_list",
    "merge_probe_streams",
    # re-exported from metrics
    "COHERENCE_BANDS",
    "_parseval_rms",
    "_compute_all_metrics",
    "_assemble_blockwise_coherence",
    # re-exported from io
    "load_probe_streams",
    "_save_rms",
    "_save_spectral_outputs",
    "_save_method_metadata",
    "_save_channel_metadata",
    "_assemble_and_save_stream",
    "process_stream_fft",
    # re-exported from types
    "BlockMetrics",
    "ExperimentBlock",
    "ProbeStream",
]


#: Extension metrics ``extract_continuous`` runs when the caller names none.
DEFAULT_EXTRA_METRICS: tuple[WindowMetric, ...] = (raw_activity(),)


def _resolve_extra_metrics(
    extra_metrics: tuple[WindowMetric, ...] | None,
) -> tuple[WindowMetric, ...]:
    """Substitute the defaults for ``None`` and validate the result."""
    if extra_metrics is None:
        extra_metrics = DEFAULT_EXTRA_METRICS
    validate_metrics(extra_metrics)
    return extra_metrics


def _results_in_block_order(
    stream: ProbeStream,
    all_results: list[tuple[ProbeStream, BlockMetrics]],
) -> list[BlockMetrics]:
    """Return *stream*'s results in ``stream.blocks`` order.

    Ordering by ``block_index`` is wrong once a surface-finding recording is
    merged in: that index is per-recording, so the surface blocks restart at
    0 and collide with the main recording's.

    The collision matters because the canonical channel table is built by
    *first-seen* order in ``build_channel_table``, and it is built twice from
    two different lists -- ``_save_channel_metadata`` walks ``stream.blocks``
    while ``_build_channel_maps`` walks these results. Sorting by a colliding
    index reorders one and not the other, so the saved ``channels.*.npy``
    rows stop matching the correlation/coherency rows that
    ``row_channels.json`` indexes, with nothing raised. Keying off
    ``stream.blocks`` makes the two constructions identical by definition.

    Only reachable with >=2 main blocks *and* a surface block, which is why
    equal-count sessions never showed it.

    Parameters
    ----------
    stream : ProbeStream
        The stream whose results to collect.
    all_results : list[tuple[ProbeStream, BlockMetrics]]
        Every ``(stream, result)`` pair, in arbitrary completion order.

    Returns
    -------
    list[BlockMetrics]
        One result per block, aligned to ``stream.blocks``.
    """
    # id() keys because ExperimentBlock is an unhashable dataclass; these are
    # the same objects that were submitted for processing.
    by_block = {id(r.block): r for s, r in all_results if s is stream}
    return [by_block[id(block)] for block in stream.blocks]


def _skip_short_blocks(
    streams: list[ProbeStream], window_duration: float
) -> None:
    """Remove blocks that cannot provide a full analysis window."""
    for stream in streams:
        usable_blocks = []
        for block in stream.blocks:
            sources = [
                source
                for source in (block.recording, block.lfp_recording)
                if source is not None
            ]
            if any(
                source.get_num_samples()
                < int(window_duration * source.get_sampling_frequency())
                for source in sources
            ):
                logger.warning(
                    "[FFT] Skipping %s block %s (%.3fs): shorter than "
                    "the %.3fs analysis window",
                    stream.stream_name,
                    block.block_index,
                    min(
                        source.get_num_samples()
                        / source.get_sampling_frequency()
                        for source in sources
                    ),
                    window_duration,
                )
                continue
            usable_blocks.append(block)
        if not usable_blocks:
            raise ValueError(
                f"No blocks in {stream.stream_name} are long enough "
                f"for the {window_duration:g}s analysis window"
            )
        stream.blocks = usable_blocks


def _load_legacy_streams(
    session_folder: Path,
    results_folder: Path,
    stream_to_use: str | None,
    main_recording_min_secs: int,
    probe_surface_finding: Path | None,
    rms_window_duration: float,
) -> list[ProbeStream]:
    """Retain session-wide discovery for callers without saved plans."""
    neuropix_streams, ecephys_compressed_folder, num_blocks = (
        get_ecephys_stream_names(session_folder)
    )

    if stream_to_use is not None:
        logger.debug(
            f"[FFT] Stream filter active: only processing {stream_to_use}"
        )

    # Load raw recordings into ProbeStream objects
    streams = load_probe_streams(
        neuropix_streams,
        num_blocks,
        ecephys_compressed_folder,
        results_folder,
        stream_to_use=stream_to_use,
        main_recording_min_secs=main_recording_min_secs,
    )

    # Handle separate surface-finding asset
    if probe_surface_finding is not None:
        (
            neuropix_streams_surface,
            ecephys_compressed_folder_surface,
            num_blocks_surface,
        ) = get_ecephys_stream_names(probe_surface_finding)

        # Independent acquisitions need their own block count. Using the
        # main count requests nonexistent surface zarrs in 754372's session.
        if num_blocks_surface != num_blocks:
            logger.debug(
                f"[FFT] Surface-finding recording has "
                f"{num_blocks_surface} block(s) vs {num_blocks} in the "
                "main recording; using its own count"
            )

        surface_streams = load_probe_streams(
            neuropix_streams_surface,
            num_blocks_surface,
            ecephys_compressed_folder_surface,
            results_folder,
            stream_to_use=stream_to_use,
            main_recording_min_secs=main_recording_min_secs,
            block_source="surface",
        )
        streams = merge_probe_streams(streams, surface_streams)

    _skip_short_blocks(streams, rms_window_duration)
    return streams


def extract_continuous(
    sorting_folder: Path,
    results_folder: Path,
    stream_to_use: str | None = None,
    main_recording_min_secs: int = 600,
    probe_surface_finding: Path | None = None,
    rms_window_interval: float = 30.0,
    rms_window_duration: float = 4.0,
    num_parallel_jobs: int = 4,
    session_folder: Path | None = None,
    # Legacy parameters kept for API compatibility (ignored)
    coherence_duration: float = 60.0,
    coherence_window_duration: float = 2.0,
    lfp_freq_min: float = 1,
    lfp_freq_max: float = 300,
    target_sample_rate: float = 1250,
    target_freq_resolution_psd: float = 0.5,
    chunk_duration: float = 15.0,
    lfp_correlation_min_secs: int = 600,
    lfp_correlation_num_bins: int = 5,
    lfp_bandpass_margin_ms: float = 3000.0,
    coherence_block_source: CoherenceBlockSource = "all",
    extra_metrics: tuple[WindowMetric, ...] | None = None,
    execution: "PlannedExtraction | None" = None,
):
    """Extract QC metrics from raw ephys data using FFT-based computation.

    Computes AP and LFP RMS, LFP power spectral density, and
    per-band coherence matrices directly from the raw recording
    via FFT.

    Parameters
    ----------
    sorting_folder : Path
        Path to the sorted data folder.
    results_folder : Path
        Path where output files will be saved.
    stream_to_use : str or None
        If provided, only process this stream. Accepts either the full
        Open Ephys stream name or the probe/collection token (e.g.
        ``"ProbeA"``); the token also selects the paired LFP stream.
    main_recording_min_secs : int
        Minimum duration (seconds) to classify as main recording.
    probe_surface_finding : Path or None
        Path to surface-finding data asset, if separate.
    rms_window_interval : float
        Maximum interval in seconds between windows.
    rms_window_duration : float
        Duration of each window in seconds (LFP metrics + RMS).
        Blocks whose AP or paired LFP source is shorter than one window
        are skipped with a warning. A stream with no usable blocks raises
        ``ValueError``.
    num_parallel_jobs : int
        Number of blocks to process in parallel.
    session_folder : Path or None
        Path to the raw session folder (holding ``ecephys_compressed``). If
        given, it is used directly; otherwise it is derived from
        ``sorting_folder`` by stripping the ``_sorted...`` suffix, which
        assumes the raw and sorted folders are siblings. Pass this explicitly
        when the caller knows the raw folder's location (e.g. a pipeline that
        mounts raw and sorted assets under unrelated parents) so the sibling
        assumption is not required.
    coherence_block_source : {"all", "main", "surface"}
        Block provenance used to aggregate correlation and coherency. Other
        metrics and channel metadata continue to use all blocks. For known
        main-only data, ``"surface"`` omits these optional matrices with a
        warning and records the omission in method metadata. It does not
        substitute main data. Unresolved roles remain errors.
    execution : PlannedExtraction or None
        Prevalidated saved decisions and mounted inputs; bypasses discovery.
    extra_metrics : tuple[WindowMetric, ...] or None
        Immutable metric configurations beyond the built-in QC metrics.
        ``None`` runs :data:`DEFAULT_EXTRA_METRICS`; a tuple replaces them, so
        ``()`` runs none. Each block creates its own accumulator; stream
        adapters pool results after workers finish.
    """
    extra_metrics = _resolve_extra_metrics(extra_metrics)
    if session_folder is None:
        session_folder = Path(str(sorting_folder).split("_sorted")[0])
    if coherence_block_source not in {"all", "main", "surface"}:
        raise ValueError(
            "coherence_block_source must be 'all', 'main', or 'surface'"
        )
    logger.debug("[FFT] Coherency blocks=%s", coherence_block_source)

    # Enable multi-threaded wavpack decompression if available
    try:
        from wavpack_numcodecs import set_num_decoding_threads

        set_num_decoding_threads(num_parallel_jobs)
        logger.debug(
            f"[FFT] WavPack decoding threads set to {num_parallel_jobs}"
        )
    except ImportError:
        pass

    if execution is not None:
        execution.check_request(stream_to_use, rms_window_duration)
        streams = [execution.stream]
    else:
        streams = _load_legacy_streams(
            session_folder,
            results_folder,
            stream_to_use,
            main_recording_min_secs,
            probe_surface_finding,
            rms_window_duration,
        )

    for stream in streams:
        status = coherence_block_status(
            coherence_block_source,
            (block_source(b, main_recording_min_secs) for b in stream.blocks),
        )
        if status == "unavailable":
            raise ValueError(
                f"coherence_block_source={coherence_block_source!r} has no "
                f"matching blocks for stream(s): {stream.probe_name}"
            )
        if status == "omitted":
            logger.warning(
                "Surface coherency omitted for %s: only main-recording "
                "data is available. Other QC metrics and spike extraction "
                "can continue.",
                stream.probe_name,
                extra={
                    "event": "metrics.surface_coherency_omitted",
                    "category": "data_warning",
                    "collection": stream.probe_name,
                },
            )

    # Divide FFT threads across pool workers to avoid oversubscription
    n_cpus = os.cpu_count() or 1
    fft_workers = max(1, n_cpus // max(1, num_parallel_jobs))

    # Count total blocks for logging
    total_blocks = sum(len(s.blocks) for s in streams)
    block_ids = {
        id(block): f"{stream.stream_name}/block-{ordinal}"
        for stream in streams
        for ordinal, block in enumerate(stream.blocks)
    }
    logger.info(
        "Processing %s stream(s), %s block tasks with %s workers",
        len(streams),
        total_blocks,
        num_parallel_jobs,
        extra={
            "event": "metrics.started",
            "stream_count": len(streams),
            "block_count": total_blocks,
            "worker_count": num_parallel_jobs,
        },
    )

    def _process_block(block: ExperimentBlock) -> BlockMetrics:
        """Process one block: all metrics from sparse windows."""
        with scipy.fft.set_workers(fft_workers):
            block_start = datetime.now()
            label = block_ids[id(block)]
            logger.debug(
                f"[FFT] {label}: starting "
                f"({block.recording.get_duration():.0f}s, "
                f"{block.recording.get_num_channels()} ch)",
                extra={
                    "event": "block.started",
                    "block_id": label,
                    "block_index": block.block_index,
                },
            )

            result = _compute_all_metrics(
                block,
                window_interval=rms_window_interval,
                window_duration=rms_window_duration,
                extra_metrics=extra_metrics,
                block_id=block_ids[id(block)],
                main_recording_min_secs=main_recording_min_secs,
            )

            total = (datetime.now() - block_start).total_seconds()
            n_win = len(result.timestamps)
            logger.debug(
                f"[FFT] {label}: done ({n_win} windows, {total:.0f}s)",
                extra={
                    "event": "block.completed",
                    "block_id": label,
                    "window_count": n_win,
                    "duration_s": total,
                },
            )

            return result

    # --- Execute all blocks across all streams ---
    start = datetime.now()

    all_blocks = [
        (stream, block) for stream in streams for block in stream.blocks
    ]

    if num_parallel_jobs <= 1:
        all_results = [
            (stream, _process_block(block)) for stream, block in all_blocks
        ]
    else:
        all_results = []
        with ThreadPoolExecutor(max_workers=num_parallel_jobs) as pool:
            futures = {
                pool.submit(_process_block, block): (stream, block)
                for stream, block in all_blocks
            }
            for future in as_completed(futures):
                stream, block = futures[future]
                try:
                    all_results.append((stream, future.result()))
                except Exception:
                    logger.debug(
                        f"[FFT] Block "
                        f"{stream.stream_name}[{block.block_index}]"
                        f" failed",
                        exc_info=True,
                        extra={
                            "event": "block.failed",
                            "stream": stream.stream_name,
                            "block_index": block.block_index,
                        },
                    )
                    raise

    # --- Assemble per stream ---
    for stream in streams:
        results = _results_in_block_order(stream, all_results)

        _assemble_and_save_stream(
            stream,
            results,
            rms_window_interval=rms_window_interval,
            rms_window_duration=rms_window_duration,
            coherence_block_source=coherence_block_source,
            extra_metrics=extra_metrics,
        )

    total_elapsed = (datetime.now() - start).total_seconds()
    logger.info(
        "All streams complete in %.1fs",
        total_elapsed,
        extra={"event": "metrics.completed", "duration_s": total_elapsed},
    )

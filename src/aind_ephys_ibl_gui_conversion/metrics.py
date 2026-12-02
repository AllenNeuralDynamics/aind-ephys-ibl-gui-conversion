"""FFT-based ephys metric computation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from typing import Literal
from uuid import uuid4

import numpy as np
import scipy.fft

from aind_ephys_ibl_gui_conversion.channel_metadata import (
    build_channel_table,
    depth_sorted_shank_rows,
    normalized_channel_groups,
)
from aind_ephys_ibl_gui_conversion.coherence_policy import (
    coherence_block_status,
)
from aind_ephys_ibl_gui_conversion.metric_context import (
    BlockContext,
    SourceContext,
    metadata_array,
)
from aind_ephys_ibl_gui_conversion.metric_extensions import (
    WindowMetric,
    validate_metrics,
)
from aind_ephys_ibl_gui_conversion.spectral_accumulators import (
    CrossSpectralAccumulator,
    PsdAccumulator,
    RmsAccumulator,
    parseval_rms,
)
from aind_ephys_ibl_gui_conversion.types import (
    BlockMetrics,
    ChannelTable,
    ExperimentBlock,
    ShankChannels,
)
from aind_ephys_ibl_gui_conversion.window_pipeline import (
    FftRequest,
    MetricDefinition,
    WindowPlan,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COHERENCE_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4),
    "theta": (4, 12),
    "alpha": (12, 30),
    "beta": (30, 100),
    "gamma": (100, 300),
}

CoherenceBlockSource = Literal["all", "main", "surface"]


def block_source(
    block: ExperimentBlock,
    main_recording_min_secs: float = 600.0,
) -> Literal["main", "surface", "unknown"]:
    """Return explicit block provenance, with a duration fallback."""
    if block.source is not None:
        return block.source
    return "main" if block.duration >= main_recording_min_secs else "surface"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _parseval_rms(
    X: np.ndarray,
    freq_mask: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Band-limited RMS via Parseval's theorem.

    Parameters
    ----------
    X : np.ndarray
        One-sided FFT coefficients, shape ``(n_freqs, n_channels)``.
    freq_mask : np.ndarray
        Boolean mask selecting frequency bins for the band.
    n_samples : int
        Number of time-domain samples in the original window.

    Returns
    -------
    np.ndarray
        RMS per channel, shape ``(n_channels,)``.
    """
    # For one-sided FFT of a real signal, interior bins (not DC or
    # Nyquist) are doubled to account for the missing negative freqs.
    # Our LFP and AP masks never include DC or Nyquist, so all
    # selected bins get the 2x factor.
    return parseval_rms(X, freq_mask, n_samples)


def _normalize_spectral_estimates(
    Sij: dict[str, np.ndarray],
    psd_accum: np.ndarray,
    n_windows: int,
    window_power: float,
    fs_lfp: float,
    lfp_mask: np.ndarray,
    lfp_freqs: np.ndarray,
    bands: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Normalize accumulated PSD and cross-spectral density.

    Parameters
    ----------
    Sij : dict[str, np.ndarray]
        Accumulated cross-spectral density per band.
    psd_accum : np.ndarray
        Accumulated PSD power, shape ``(n_lfp_bins, n_channels)``.
    n_windows : int
        Number of FFT windows that were accumulated.
    window_power : float
        Sum of squared Hann window coefficients.
    fs_lfp : float
        LFP sampling frequency in Hz.
    lfp_mask : np.ndarray
        Boolean mask for LFP frequency bins.
    lfp_freqs : np.ndarray
        Full array of LFP frequencies from rfftfreq.
    bands : dict[str, tuple[float, float]]
        Frequency bands used for coherency.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict, dict]
        ``(psd_power, psd_freqs, correlation, coherency)``
    """
    # --- Normalize PSD ---
    psd_full = (psd_accum / (n_windows * window_power * fs_lfp)).astype(
        np.float32
    )
    # One-sided doubling (all bins are interior -- DC and Nyquist
    # are excluded by the LFP mask)
    psd_full *= 2.0
    psd_power = psd_full
    psd_freqs = lfp_freqs[lfp_mask].astype(np.float32)

    # --- Normalize coherency over the full ephys collection ---
    correlation = {}
    complex_coherency = {}
    for band_name in bands:
        S = Sij[band_name] / n_windows
        d = np.sqrt(np.maximum(np.real(np.diag(S)), 0.0))
        d[d == 0] = 1.0
        coherency = S / np.outer(d, d)
        correlation[band_name] = np.real(coherency).astype(np.float32)
        complex_coherency[band_name] = coherency.astype(np.complex64)

    return psd_power, psd_freqs, correlation, complex_coherency


def _compute_all_metrics(
    block: ExperimentBlock,
    window_interval: float = 30.0,
    window_duration: float = 4.0,
    ap_rms_duration: float = 1.0,
    ap_freq_min: float = 300.0,
    lfp_freq_range: tuple[float, float] = (1.0, 300.0),
    bands: dict[str, tuple[float, float]] | None = None,
    min_coherency_windows: int = 20,
    extra_metrics: tuple[WindowMetric, ...] = (),
    block_id: str | None = None,
    main_recording_min_secs: float = 600.0,
) -> BlockMetrics:
    """Compute all ephys metrics from sparse windows.

    NP1 uses independent AP and LFP sources. NP2 uses one wideband source
    and shares its referenced FFT across spectral consumers. Opt-in raw
    consumers run independently within the same sparse read schedule.

    Parameters
    ----------
    block : ExperimentBlock
        Experiment block containing recording and optional LFP.
    window_interval : float
        Maximum interval in seconds between windows.  Shortened
        automatically for short recordings to ensure at least
        ``min_coherency_windows`` segments.
    window_duration : float
        Duration of each window in seconds (used for LFP metrics).
    ap_rms_duration : float
        Duration in seconds of the sub-window used for AP RMS
        at the native sample rate.
    ap_freq_min : float
        Lower edge of the AP band in Hz.
    lfp_freq_range : tuple[float, float]
        ``(low, high)`` frequency edges for the LFP band.
    bands : dict or None
        Frequency bands for coherency.  Defaults to COHERENCE_BANDS.
    min_coherency_windows : int
        Minimum number of windows for coherency estimation.
    extra_metrics : tuple[WindowMetric, ...]
        Opt-in configurations resolved against the immutable block context.
    block_id : str or None
        Unique identity within extraction; standalone calls generate an ID.
    main_recording_min_secs : float
        Duration fallback used when block provenance is not explicit.
    """
    validate_metrics(extra_metrics)
    recording = block.recording
    lfp_recording = block.lfp_recording
    if bands is None:
        bands = COHERENCE_BANDS

    fs = recording.get_sampling_frequency()
    n_samples_total = recording.get_num_samples()
    duration_total = n_samples_total / fs
    timing = block.lfp_timing or {}
    overlap_start = timing.get("overlap_start_s", 0.0)
    overlap_end = timing.get("overlap_end_s", duration_total)
    lfp_offset = timing.get("lfp_offset_s", 0.0)
    usable_duration = overlap_end - overlap_start
    if usable_duration < window_duration:
        raise ValueError(
            "AP/LFP shared interval is shorter than the QC window"
        )

    # Adaptive interval: ensure enough windows for coherency
    interval = max(
        window_duration,
        min(window_interval, usable_duration / min_coherency_windows),
    )

    window_starts_sec = np.arange(
        overlap_start, overlap_end - window_duration, interval
    )
    n_windows = len(window_starts_sec)
    if n_windows == 0:
        n_windows = 1
        window_starts_sec = np.array([overlap_start])
    window_samples = int(window_duration * fs)
    timestamps = window_starts_sec + window_duration / 2.0

    # Determine LFP source and its sample rate
    lfp_src = lfp_recording if lfp_recording is not None else recording
    fs_lfp = lfp_src.get_sampling_frequency()

    # LFP spectral parameters (direct FFT, no decimation)
    lfp_window_samples = int(window_duration * fs_lfp)
    lfp_freqs = scipy.fft.rfftfreq(lfp_window_samples, d=1.0 / fs_lfp)

    # AP RMS setup
    if lfp_recording is not None:
        # 1.0: separate short FFT on AP recording
        ap_samples = int(ap_rms_duration * fs)
        ap_freqs = scipy.fft.rfftfreq(ap_samples, d=1.0 / fs)
        ap_mask = ap_freqs > ap_freq_min
    else:
        # 2.0: AP RMS extracted from same wideband FFT as LFP
        ap_mask = lfp_freqs > ap_freq_min
    lfp_mask = (lfp_freqs >= lfp_freq_range[0]) & (
        lfp_freqs <= lfp_freq_range[1]
    )

    # Build band masks
    band_masks = {}
    for band_name, (lo, hi) in bands.items():
        band_masks[band_name] = (lfp_freqs >= lo) & (lfp_freqs < hi)

    # Hann window (precomputed, shared across all windows)
    hann = np.hanning(lfp_window_samples).astype(np.float32)
    window_power = np.sum(hann**2)  # for PSD normalization
    # RMS correction: undo the power loss from windowing
    rms_correction = np.sqrt(lfp_window_samples / window_power)

    # Channel group / shank info (from the LFP source)
    channel_groups = normalized_channel_groups(lfp_src)
    channel_locations = lfp_src.get_channel_locations()
    unique_groups = np.unique(channel_groups)
    shank_info = {}
    for group_val in unique_groups:
        ch_mask = channel_groups == group_val
        ch_indices = np.where(ch_mask)[0]
        locs = channel_locations[ch_indices]
        # Depth first, then lateral position. Probes with several contacts at
        # one depth (e.g. NP2.0 two-column banks) would otherwise be ordered by
        # whatever the recording channel order happens to be, so the column a
        # given matrix row belongs to could flip from depth to depth.
        depth_order = np.lexsort((locs[:, 0], locs[:, 1]))
        shank_info[group_val] = {
            "indices": ch_indices,
            "depth_order": depth_order,
        }

    n_lfp_channels = lfp_src.get_num_channels()

    lfp_request = FftRequest(
        "lfp",
        lfp_window_samples,
        reference="median",
        demean=True,
        taper="hann",
    )
    ap_request = (
        FftRequest("ap", ap_samples)
        if lfp_recording is not None
        else lfp_request
    )
    ap_fft_samples = (
        ap_samples if lfp_recording is not None else lfp_window_samples
    )
    ap_context = SourceContext.from_recording(
        recording, window_samples, window_starts_sec
    )
    context = BlockContext(
        block_index=block.block_index,
        block_source=block_source(block, main_recording_min_secs),
        duration_seconds=float(duration_total),
        window_starts_seconds=metadata_array(window_starts_sec),
        timestamps=metadata_array(timestamps),
        ap=ap_context,
        lfp=(
            SourceContext.from_recording(
                lfp_src, lfp_window_samples, window_starts_sec - lfp_offset
            )
            if lfp_recording is not None
            else ap_context
        ),
        ap_fft=ap_request,
        lfp_fft=lfp_request,
        lfp_window_power=float(window_power),
        block_id=block_id if block_id is not None else str(uuid4()),
    )
    definitions = (
        MetricDefinition(
            "rms_ap",
            (context.ap_fft,),
            partial(
                RmsAccumulator,
                context.n_windows,
                context.ap.n_channels,
                ap_mask,
                ap_fft_samples,
                1.0 if lfp_recording is not None else rms_correction,
            ),
        ),
        MetricDefinition(
            "rms_lfp",
            (context.lfp_fft,),
            partial(
                RmsAccumulator,
                context.n_windows,
                context.lfp.n_channels,
                lfp_mask,
                lfp_window_samples,
                rms_correction,
            ),
        ),
        MetricDefinition(
            "psd",
            (context.lfp_fft,),
            partial(PsdAccumulator, lfp_mask, n_lfp_channels),
        ),
        MetricDefinition(
            "cross_power",
            (context.lfp_fft,),
            partial(CrossSpectralAccumulator, band_masks, n_lfp_channels),
        ),
    )
    extensions = tuple(metric.define(context) for metric in extra_metrics)
    if any(
        metric.name != definition.name
        for metric, definition in zip(extra_metrics, extensions, strict=True)
    ):
        raise ValueError("Metric registration and definition names differ")
    plan = WindowPlan(
        definitions + extensions,
        n_windows=context.n_windows,
        source_samples={
            "ap": context.ap.read_samples,
            "lfp": context.lfp.read_samples,
        },
        separate_lfp=context.separate_lfp,
    )

    # --- Main loop: submit all reads, process as completed ---
    n_read_workers = min(8, n_windows)

    def _read_window(idx: int) -> tuple[int, np.ndarray, np.ndarray | None]:
        """Read AP (or wideband) + LFP windows for one index."""
        s = int(context.ap.window_starts[idx])
        ap_data = recording.get_traces(
            start_frame=s,
            end_frame=s + window_samples,
            return_in_uV=True,
        )
        lfp_data = None
        if lfp_recording is not None:
            s_lfp = int(context.lfp.window_starts[idx])
            e_lfp = s_lfp + context.lfp.read_samples
            lfp_data = lfp_src.get_traces(
                start_frame=s_lfp,
                end_frame=e_lfp,
                return_in_uV=True,
            )
        return idx, ap_data, lfp_data

    # Bounded prefetch: keep n_read_workers reads in flight at a time
    # to avoid buffering all windows in memory simultaneously.
    with ThreadPoolExecutor(max_workers=n_read_workers) as pool:
        pending: dict[object, int] = {}
        next_submit = 0

        def _submit_up_to(limit: int) -> None:
            """Submit reads until *limit* are in flight."""
            nonlocal next_submit
            while next_submit < n_windows and len(pending) < limit:
                f = pool.submit(_read_window, next_submit)
                pending[f] = next_submit
                next_submit += 1

        _submit_up_to(n_read_workers)

        while pending:
            done = next(as_completed(pending))
            del pending[done]
            _submit_up_to(n_read_workers)

            i, raw_data, lfp_data = done.result()
            plan.consume(i, raw_data, lfp_data)

    metric_results = plan.finish()
    rms_ap = metric_results.pop("rms_ap")
    rms_lfp = metric_results.pop("rms_lfp")
    psd_accum = metric_results.pop("psd")
    Sij = metric_results.pop("cross_power")
    psd_power, psd_freqs, correlation, complex_coherency = (
        _normalize_spectral_estimates(
            Sij,
            psd_accum,
            n_windows,
            window_power,
            fs_lfp,
            lfp_mask,
            lfp_freqs,
            bands,
        )
    )

    # Build shank channel metadata from the already-computed shank_info
    shank_channels = []
    for group_val, info in shank_info.items():
        idx = info["indices"]
        order = info["depth_order"]
        shank_channels.append(
            ShankChannels(
                shank_index=int(group_val) + 1,
                channel_indices=idx[order].astype(np.int64, copy=True),
                locations=channel_locations[idx[order]].copy(),
            )
        )

    # Convert from µV to V (GUI expects volts, multiplies by 1e6)
    uV_to_V = np.float32(1e-6)

    return BlockMetrics(
        block=block,
        rms_ap=rms_ap * uV_to_V,
        rms_lfp=rms_lfp * uV_to_V,
        timestamps=timestamps.astype(np.float64),
        correlation=correlation,
        coherency=complex_coherency,
        psd_power=psd_power * uV_to_V**2,  # PSD is power (V²/Hz)
        psd_freqs=psd_freqs,
        shank_channels=shank_channels,
        metric_results=metric_results,
        metric_stats=plan.stats,
        metric_context=context,
    )


def _build_channel_maps(
    results: list[BlockMetrics],
) -> tuple[ChannelTable, list[np.ndarray], int]:
    """Build channel index maps for combining blocks with overlapping channels.

    Returns
    -------
    channel_table : ChannelTable
        Unique channel metadata in canonical table order.
    block_channel_maps : list[np.ndarray]
        Per-block arrays mapping each block channel to its index in
        ``channel_table``.
    total_n_channels : int
        Number of unique channels.
    """
    recordings = [r.block.recording for r in results]
    channel_table, block_channel_maps = build_channel_table(recordings)
    return channel_table, block_channel_maps, len(channel_table.raw_ind)


def _build_row_channels_metadata(
    results: list[BlockMetrics],
    block_channel_maps: list[np.ndarray],
    channel_table: ChannelTable,
    main_recording_min_secs: float = 600.0,
) -> dict:
    """Build the self-describing row map for saved full matrices."""
    all_shanks = sorted(
        {sc.shank_index for result in results for sc in result.shank_channels}
    )
    shanks = {}
    for shank_index in all_shanks:
        shank_ind = shank_index - 1
        shank_rows = depth_sorted_shank_rows(channel_table, shank_ind)
        block_entries = []
        for block_idx, (result, block_map) in enumerate(
            zip(results, block_channel_maps, strict=True)
        ):
            match = [
                sc
                for sc in result.shank_channels
                if sc.shank_index == shank_index
            ]
            if not match:
                continue
            rec = result.block.recording
            label = block_source(result.block, main_recording_min_secs)
            rows = block_map[match[0].channel_indices].astype(int).tolist()
            block_entries.append(
                {
                    "block_index": block_idx,
                    "label": label,
                    "rows": rows,
                    "n_channels": len(rows),
                    "duration_s": float(rec.get_duration()),
                    # Aggregation weight for this block. Every per-row and
                    # per-pair weight is derivable from these plus ``rows``.
                    "n_windows": int(result.rms_ap.shape[0]),
                }
            )
        shanks[str(shank_ind)] = {
            "rows": shank_rows.astype(int).tolist(),
            "legacy_file_index": shank_index,
            "blocks": block_entries,
        }
    return {
        "version": 3,
        "matrix_rows": np.arange(
            len(channel_table.raw_ind), dtype=int
        ).tolist(),
        "matrix_row_order": "channel_table",
        "shanks": shanks,
    }


def _assemble_blockwise_coherence(
    results: list[BlockMetrics],
    main_recording_min_secs: float = 600.0,
    coherence_block_source: CoherenceBlockSource = "all",
) -> dict:
    """Assemble per-block coherence into full channel-table matrices.

    Parameters
    ----------
    results : list[BlockMetrics]
        Per-block results from ``_compute_all_metrics``.
    main_recording_min_secs : float
        Duration threshold to classify blocks as main vs surface.
    coherence_block_source : {"all", "main", "surface"}
        Which block provenance contributes to correlation and coherency.
        PSD and channel support continue to include every block.

    Returns
    -------
    dict
        ``correlation``, ``coherency``, ``psd_power``, ``psd_freqs``,
        ``channel_blocks``
    """
    channel_table, block_channel_maps, total_n_channels = _build_channel_maps(
        results
    )
    coherence_result_ids = {
        id(result)
        for result in results
        if coherence_block_source == "all"
        or block_source(result.block, main_recording_min_secs)
        == coherence_block_source
    }
    selection = coherence_block_status(
        coherence_block_source,
        (block_source(r.block, main_recording_min_secs) for r in results),
    )
    if not coherence_result_ids and selection != "omitted":
        raise ValueError(
            f"no {coherence_block_source!r} blocks are available for coherency"
        )

    # Assemble full matrices with n_windows-weighted averaging for overlaps.
    combined_correlation = {}
    combined_coherency = {}
    all_bands = {
        band
        for result in results
        if id(result) in coherence_result_ids
        for band in result.correlation
    }
    for band_name in all_bands:
        corr_mat = np.zeros(
            (total_n_channels, total_n_channels), dtype=np.float32
        )
        coh_mat = np.zeros(
            (total_n_channels, total_n_channels), dtype=np.complex64
        )
        weight = np.zeros(
            (total_n_channels, total_n_channels), dtype=np.float32
        )
        for ch_map, result in zip(block_channel_maps, results, strict=True):
            if id(result) not in coherence_result_ids:
                continue
            if band_name not in result.correlation:
                continue
            n_win = result.rms_ap.shape[0]
            block_corr = result.correlation[band_name]
            block_coh = result.coherency[band_name]
            corr_mat[np.ix_(ch_map, ch_map)] += block_corr * n_win
            coh_mat[np.ix_(ch_map, ch_map)] += block_coh * n_win
            weight[np.ix_(ch_map, ch_map)] += n_win
        mask = weight > 0
        corr_mat[mask] /= weight[mask]
        coh_mat[mask] /= weight[mask]
        combined_correlation[band_name] = corr_mat
        combined_coherency[band_name] = coh_mat

    # PSD: assemble with n_windows-weighted averaging for overlaps
    n_lfp_freqs = results[0].psd_power.shape[0]
    combined_psd = np.zeros((n_lfp_freqs, total_n_channels), dtype=np.float32)
    psd_weight = np.zeros(total_n_channels, dtype=np.float32)
    for ch_map, result in zip(block_channel_maps, results):
        n_win = result.rms_ap.shape[0]
        n_ch = result.psd_power.shape[1]
        idx = ch_map[:n_ch]
        combined_psd[:, idx] += result.psd_power * n_win
        psd_weight[idx] += n_win
    psd_mask = psd_weight > 0
    combined_psd[:, psd_mask] /= psd_weight[psd_mask]

    # Channel blocks metadata
    channel_blocks_meta = []
    for block_idx, (r, ch_map) in enumerate(zip(results, block_channel_maps)):
        rec = r.block.recording
        label = block_source(r.block, main_recording_min_secs)
        channel_blocks_meta.append(
            {
                "block_index": block_idx,
                "channel_indices": ch_map.tolist(),
                "label": label,
                "n_channels": rec.get_num_channels(),
                "duration_s": float(rec.get_duration()),
                "used_for_coherence": coherence_block_source == "all"
                or label == coherence_block_source,
            }
        )

    return {
        "correlation": combined_correlation,
        "coherency": combined_coherency,
        "psd_power": combined_psd,
        "psd_freqs": results[0].psd_freqs,
        "channel_blocks": channel_blocks_meta,
        "row_channels": _build_row_channels_metadata(
            results,
            block_channel_maps,
            channel_table,
            main_recording_min_secs=main_recording_min_secs,
        ),
    }

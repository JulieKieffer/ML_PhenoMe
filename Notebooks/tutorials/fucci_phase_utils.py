from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px


def normalize_linear_01(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D linear signal to [0, 1] per track without log scaling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmax, vmin):
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)


def smooth_moving_avg(
    values: np.ndarray,
    window: int = 20,
    stride: int = 1,
) -> np.ndarray:
    """Smooth a 1D signal adaptively when tracks are short or strided."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.copy()

    # Adjust window for stride so 20-frame smoothing isn't stretched across 30x jumps,
    # and clamp to the number of available points in the track.
    stride_safe = max(1, int(stride))
    scaled_window = max(1, int(round(window / stride_safe)))
    eff_window = max(1, min(int(window), scaled_window, n))

    if eff_window <= 1 or n == 1:
        return arr.copy()

    pad = eff_window // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    kernel = np.ones(eff_window, dtype=np.float64) / float(eff_window)
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[:n]


def find_onset_frame(
    smoothed_onset: np.ndarray,
    frames: np.ndarray,
    threshold: float = 0.05,
) -> int | None:
    """Return the first frame where the smoothed onset curve crosses above threshold."""
    idx = np.flatnonzero(smoothed_onset > threshold)
    return int(frames[idx[0]]) if len(idx) > 0 else None


def find_disappearance_frame(
    smoothed_disappear: np.ndarray,
    frames: np.ndarray,
    threshold: float = 0.05,
) -> int | None:
    """Return the first frame where the smoothed disappearance curve drops below threshold."""
    high_idx = np.flatnonzero(smoothed_disappear >= threshold)
    if len(high_idx) == 0:
        return None
    start_pos = 0 if high_idx[0] == 0 else high_idx[0]
    post_vals = smoothed_disappear[start_pos:]
    drop_rel = np.flatnonzero(post_vals < threshold)
    if len(drop_rel) == 0:
        return None
    return int(frames[start_pos + drop_rel[0]])


def classify_frame_phase(
    frame_val: int,
    t_g1_s: int | None,
    t_s_g2: int | None,
) -> str:
    """Assign a discrete cell-cycle phase label to a frame given track checkpoints."""
    if t_g1_s is not None and t_s_g2 is not None:
        if t_g1_s <= t_s_g2:
            if frame_val < t_g1_s:
                return "G1"
            if frame_val < t_s_g2:
                return "S"
            return "G2/M"
        return "G2/M" if frame_val >= t_s_g2 else "G1"
    if t_g1_s is not None and t_s_g2 is None:
        return "G1" if frame_val < t_g1_s else "S_or_later"
    if t_g1_s is None and t_s_g2 is not None:
        return "pre_G2M" if frame_val < t_s_g2 else "G2/M"
    return "unknown"


def compute_fucci_phases(
    metadata_df: pd.DataFrame,
    onset_col: str = "fucci_label_1",
    disappear_col: str = "fucci_label_0",
    smooth_window: int = 20,
    threshold: float = 0.05,
    frame_stride: int=1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute normalized/smoothed FUCCI signals, checkpoints, and frame phase labels."""
    if metadata_df is None or metadata_df.empty:
        raise ValueError("metadata_df is empty; load a FUCCI dataset first.")

    for col in ("track_id", "frame", onset_col, disappear_col):
        if col not in metadata_df.columns:
            raise KeyError(
                f"Missing required column '{col}' in metadata_df. "
                f"Available columns: {list(metadata_df.columns)}"
            )

    df = metadata_df.copy()
    df["_orig_order"] = np.arange(len(df))

    enriched_parts: list[pd.DataFrame] = []
    track_summary_rows: list[dict[str, Any]] = []

    for track_id, grp in df.groupby("track_id", sort=False):
        g = grp.sort_values("frame", kind="mergesort").copy()
        frames = g["frame"].to_numpy()

        onset_norm = normalize_linear_01(g[onset_col].to_numpy())
        disappear_norm = normalize_linear_01(g[disappear_col].to_numpy())

        # Inside the per-track loop in compute_fucci_phases:
        diffs = np.diff(frames)
        inferred_stride = int(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else int(frame_stride)
        effective_stride = max(1, int(frame_stride) if frame_stride > 1 else inferred_stride)

        onset_smooth = smooth_moving_avg(onset_norm, window=smooth_window, stride=effective_stride)
        disappear_smooth = smooth_moving_avg(disappear_norm, window=smooth_window, stride=effective_stride)

        
        
        onset_smooth = smooth_moving_avg(onset_norm, window=smooth_window)
        disappear_smooth = smooth_moving_avg(disappear_norm, window=smooth_window)

        t_g1_s = find_onset_frame(onset_smooth, frames, threshold=threshold)
        t_s_g2 = find_disappearance_frame(disappear_smooth, frames, threshold=threshold)

        g["onset_norm"] = onset_norm
        g["disappear_norm"] = disappear_norm
        g["onset_smooth_w20"] = onset_smooth
        g["disappear_smooth_w20"] = disappear_smooth
        g["t_G1_S"] = t_g1_s
        g["t_S_G2"] = t_s_g2
        g["cell_cycle_phase"] = [
            classify_frame_phase(int(f), t_g1_s, t_s_g2) for f in frames
        ]

        enriched_parts.append(g)
        track_summary_rows.append(
            {
                "track_id": track_id,
                "n_frames": len(g),
                "t_G1_S": t_g1_s,
                "t_S_G2": t_s_g2,
            }
        )

    phase_df = (
        pd.concat(enriched_parts, ignore_index=False)
        .sort_values("_orig_order")
        .drop(columns=["_orig_order"])
    )
    track_checkpoints_df = pd.DataFrame(track_summary_rows)
    return phase_df, track_checkpoints_df


def attach_phases_to_results(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno: Any | None = None,
) -> None:
    """Sync computed phase and checkpoint columns into file_df and pheno.results.metadata."""
    cols_to_sync = [
        "onset_smooth_w20",
        "disappear_smooth_w20",
        "t_G1_S",
        "t_S_G2",
        "cell_cycle_phase",
    ]

    if file_df is not None and len(file_df) == len(phase_df):
        for col in cols_to_sync:
            file_df[col] = phase_df[col].to_numpy()

    results_meta = getattr(getattr(pheno, "results", None), "metadata", None)
    if results_meta and len(results_meta) == len(phase_df):
        for i, rec in enumerate(results_meta):
            if isinstance(rec, dict):
                row = phase_df.iloc[i]
                rec["cell_cycle_phase"] = row["cell_cycle_phase"]
                rec["onset_smooth_w20"] = (
                    float(row["onset_smooth_w20"])
                    if pd.notna(row["onset_smooth_w20"])
                    else None
                )
                rec["disappear_smooth_w20"] = (
                    float(row["disappear_smooth_w20"])
                    if pd.notna(row["disappear_smooth_w20"])
                    else None
                )
                rec["t_G1_S"] = int(row["t_G1_S"]) if pd.notna(row["t_G1_S"]) else None
                rec["t_S_G2"] = int(row["t_S_G2"]) if pd.notna(row["t_S_G2"]) else None


def plot_track_signals(
    phase_df: pd.DataFrame,
    track_id: Any | None = None,
    threshold: float = 0.05,
):
    """Plot smoothed onset and disappearance curves with the threshold line for a track."""
    if phase_df.empty:
        raise ValueError("phase_df is empty.")
    selected_track = phase_df["track_id"].iloc[0] if track_id is None else track_id
    t_df = phase_df[phase_df["track_id"] == selected_track]
    plot_df = t_df.melt(
        id_vars=["frame", "cell_cycle_phase"],
        value_vars=["onset_smooth_w20", "disappear_smooth_w20"],
        var_name="signal",
        value_name="normalized_smoothed_intensity",
    )
    fig = px.line(
        plot_df,
        x="frame",
        y="normalized_smoothed_intensity",
        color="signal",
        title=f"Smoothed FUCCI signals & {threshold} threshold — track '{selected_track}'",
    )
    fig.add_hline(y=threshold, line_dash="dash", annotation_text=f"{threshold} threshold")
    return fig
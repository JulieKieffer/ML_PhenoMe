from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
from skimage.measure import regionprops

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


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
    start_pos = int(high_idx[0])
    post_vals = smoothed_disappear[start_pos:]
    drop_rel = np.flatnonzero(post_vals < threshold)
    if len(drop_rel) == 0:
        return None
    return int(frames[start_pos + int(drop_rel[0])])


def classify_frame_phase(
    frame_val: int,
    t_g1_s: int | None,
    t_s_g2: int | None,
    onset_val: float | None = None,
    disappear_val: float | None = None,
    threshold: float = 0.05,
) -> str:
    """Assign a discrete cell-cycle phase label using checkpoints and signal state."""
    has_onset = onset_val is not None and np.isfinite(onset_val)
    has_disappear = disappear_val is not None and np.isfinite(disappear_val)

    if t_g1_s is not None and t_s_g2 is not None:
        if t_g1_s <= t_s_g2:
            if frame_val < t_g1_s:
                if has_onset and onset_val > threshold:
                    return "S" if (not has_disappear or disappear_val >= threshold) else "G2/M"
                return "G1"
            if frame_val < t_s_g2:
                return "S"
            return "G2/M"
        return "G2/M" if frame_val >= t_s_g2 else "G1"

    if t_g1_s is not None and t_s_g2 is None:
        if frame_val < t_g1_s:
            return "G1"
        if has_disappear and disappear_val < threshold:
            return "G2/M"
        return "S"

    if t_g1_s is None and t_s_g2 is not None:
        if frame_val < t_s_g2:
            return "S"
        return "G2/M"

    if has_onset and has_disappear:
        if onset_val <= threshold and disappear_val >= threshold:
            return "G1"
        if onset_val > threshold and disappear_val >= threshold:
            return "S"
        if disappear_val < threshold:
            return "G2/M"

    return "unknown"


def _get_channel_2d(img: Any, channel: int = 1) -> np.ndarray | None:
    """Extract a 2D channel array from (H, W), (C, H, W), or (H, W, C) data."""
    if img is None:
        return None
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[-1] > 4:
            return arr[min(channel, arr.shape[0] - 1)]
        if arr.shape[-1] <= 4:
            return arr[..., min(channel, arr.shape[-1] - 1)]
        return arr[min(channel, arr.shape[0] - 1)]
    return None


def _get_mask_2d(mask: Any, target_shape: tuple[int, int]) -> np.ndarray | None:
    """Return a 2D boolean mask matching target_shape, squeezing singleton dims."""
    if mask is None:
        return None
    m = np.squeeze(np.asarray(mask))
    if m.ndim == 2 and m.shape == target_shape:
        return m > 0.5
    return None


def _load_single_channel_from_path(path_val: Any, channel: int = 1) -> np.ndarray | None:
    """Load a single channel from an image file path if available."""
    if not path_val:
        return None
    if isinstance(path_val, (list, tuple)) and len(path_val) > 0:
        path_val = path_val[0]
    if not isinstance(path_val, (str, Path)):
        return None
    p = Path(path_val)
    if not p.exists():
        return None

    arr: np.ndarray | None = None
    if tifffile is not None and p.suffix.lower() in {".tif", ".tiff"}:
        arr = np.asarray(tifffile.imread(str(p)))
    elif Image is not None:
        with Image.open(p) as im:
            arr = np.asarray(im)

    if arr is None or arr.size == 0:
        return None
    return _get_channel_2d(arr, channel=channel)


def _extract_path_list(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno_obj: Any = None,
) -> list[Any]:
    n = len(phase_df)
    paths: list[Any] = [None] * n

    for col in ("Path", "path", "img_path", "image_path", "filepath", "file_path"):
        if col in phase_df.columns:
            return list(phase_df[col].iloc[:n])

    if isinstance(file_df, pd.DataFrame) and len(file_df) == n:
        for col in ("Path", "path", "img_path", "image_path", "filepath", "file_path"):
            if col in file_df.columns:
                return list(file_df[col].iloc[:n])

    res = getattr(pheno_obj, "results", None) if pheno_obj is not None else None
    for attr in ("img_path", "primary_path"):
        val = getattr(res, attr, None) if res is not None else None
        if val is not None and len(val) == n:
            return list(val)

    return paths


def _fallback_scores_from_tables(phase_df: pd.DataFrame, pheno_obj: Any = None) -> pd.Series:
    n = len(phase_df)
    sources: list[pd.DataFrame] = [phase_df.reset_index(drop=True)]

    res = getattr(pheno_obj, "results", None) if pheno_obj is not None else None
    props = getattr(res, "properties", None) if res is not None else None
    if isinstance(props, pd.DataFrame) and len(props) == n:
        sources.append(props.reset_index(drop=True))

    score = np.zeros(n, dtype=np.float64)
    used_any = False

    preferred_positive = (
        "eccentricity",
        "std",
        "max",
        "cv",
        "compact",
        "round",
        "kurt",
        "skew",
        "contrast",
        "intensity",
    )
    preferred_negative = ("area",)

    for src in sources:
        for col in src.columns:
            if col in {
                "track_id",
                "frame",
                "t_G1_S",
                "t_S_G2",
                "onset_smooth_w20",
                "disappear_smooth_w20",
            }:
                continue
            if not pd.api.types.is_numeric_dtype(src[col]):
                continue
            vals = pd.to_numeric(src[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            if np.sum(finite) < 2:
                continue
            sd = float(np.std(vals[finite]))
            if sd <= 1e-12:
                continue
            z = np.zeros(n, dtype=np.float64)
            z[finite] = (vals[finite] - float(np.mean(vals[finite]))) / sd

            low = col.lower()
            if any(k in low for k in preferred_positive):
                score += z
                used_any = True
            elif any(k in low for k in preferred_negative):
                score -= 0.5 * z
                used_any = True

    if not used_any:
        score = np.arange(n, dtype=np.float64)

    return pd.Series(score, index=phase_df.index, dtype=np.float64)


def compute_h2b_mitotic_scores(
    phase_df: pd.DataFrame,
    images: Any | None = None,
    masks: Any | None = None,
    pheno: Any | None = None,
    h2b_channel: int = 1,
) -> pd.DataFrame:
    """Compute per-frame H2B nuclear condensation and shape features."""
    n_items = len(phase_df)
    rows: list[dict[str, float]] = []

    img_container = images
    if img_container is None and pheno is not None:
        for attr_path in (("results", "images"), ("dataset", "images"), ("images",)):
            obj = pheno
            ok = True
            for a in attr_path:
                obj = getattr(obj, a, None) if obj is not None else None
                if obj is None:
                    ok = False
                    break
            if ok and len(obj) == n_items:
                img_container = obj
                break

    mask_container = masks
    if mask_container is None and pheno is not None:
        for attr_path in (("results", "masks"), ("dataset", "masks"), ("masks",)):
            obj = pheno
            ok = True
            for a in attr_path:
                obj = getattr(obj, a, None) if obj is not None else None
                if obj is None:
                    ok = False
                    break
            if ok and len(obj) == n_items:
                mask_container = obj
                break

    path_list = _extract_path_list(phase_df, None, pheno)

    for i in range(n_items):
        ch1: np.ndarray | None = None
        if img_container is not None and len(img_container) > i:
            ch1 = _get_channel_2d(img_container[i], channel=h2b_channel)
        if ch1 is None and len(path_list) > i:
            ch1 = _load_single_channel_from_path(path_list[i], channel=h2b_channel)

        if ch1 is None or ch1.size == 0:
            rows.append(
                {
                    "h2b_mean": np.nan,
                    "h2b_cv": np.nan,
                    "h2b_eccentricity": np.nan,
                    "h2b_area": np.nan,
                    "h2b_mitotic_score": np.nan,
                }
            )
            continue

        ch1_f = np.asarray(ch1, dtype=np.float64)

        mask_i: np.ndarray | None = None
        if mask_container is not None and len(mask_container) > i:
            mask_i = _get_mask_2d(mask_container[i], ch1_f.shape)

        if mask_i is None or not np.any(mask_i):
            thresh = float(np.median(ch1_f) + 0.5 * np.std(ch1_f))
            mask_i = ch1_f > thresh
            if np.sum(mask_i) < 5:
                mask_i = ch1_f > float(np.percentile(ch1_f, 75))

        vals = ch1_f[mask_i] if np.any(mask_i) else ch1_f.ravel()
        mean_val = float(np.mean(vals)) if vals.size else 0.0
        std_val = float(np.std(vals)) if vals.size else 0.0

        shifted_vals = vals - float(np.min(vals)) if vals.size else vals
        shifted_mean = float(np.mean(shifted_vals)) if shifted_vals.size else 0.0
        shifted_max = float(np.max(shifted_vals)) if shifted_vals.size else 0.0

        cv_val = std_val / (abs(shifted_mean) + 1e-6)
        contrast_ratio = shifted_max / (abs(shifted_mean) + 1e-6)

        ecc = 0.0
        if np.any(mask_i):
            props = regionprops(mask_i.astype(np.uint8), intensity_image=ch1_f)
            if props:
                ecc = float(props[0].eccentricity)

        area = float(np.sum(mask_i))
        mitotic_score = 0.45 * cv_val + 0.35 * contrast_ratio + 0.20 * ecc

        rows.append(
            {
                "h2b_mean": mean_val,
                "h2b_cv": cv_val,
                "h2b_eccentricity": ecc,
                "h2b_area": area,
                "h2b_mitotic_score": mitotic_score,
            }
        )

    out_df = pd.DataFrame(rows)
    if len(out_df) > 0 and out_df["h2b_mitotic_score"].isna().all():
        fb_score = _fallback_scores_from_tables(phase_df, pheno)
        out_df["h2b_mitotic_score"] = fb_score.to_numpy()
        out_df["h2b_mean"] = fb_score.to_numpy()
        out_df["h2b_cv"] = 0.0
        out_df["h2b_eccentricity"] = 0.0
        out_df["h2b_area"] = 0.0

    return out_df


def refine_g2_m_phases(
    phase_df: pd.DataFrame,
    mitotic_df: pd.DataFrame | None = None,
    m_quantile: float = 0.70,
    force_resplit: bool = False,
) -> pd.DataFrame:
    """Split 'G2/M' frames into 'G2' and 'M' using H2B nuclear condensation scores."""
    df = phase_df.copy().reset_index(drop=True)

    if mitotic_df is not None and len(mitotic_df) == len(df):
        mit_aligned = mitotic_df.reset_index(drop=True)
        for col in mit_aligned.columns:
            df[col] = mit_aligned[col].to_numpy()

    if "h2b_mitotic_score" not in df.columns:
        return df

    if force_resplit and "cell_cycle_phase" in df.columns:
        existing = set(df["cell_cycle_phase"].dropna())
        if "G2" in existing or "M" in existing:
            df.loc[df["cell_cycle_phase"].isin(["G2", "M", "G2/M"]), "cell_cycle_phase"] = "G2/M"

    g2m_mask = df["cell_cycle_phase"] == "G2/M"
    if not np.any(g2m_mask):
        return df

    scores = df.loc[g2m_mask, "h2b_mitotic_score"].to_numpy(dtype=np.float64)
    finite_scores = scores[np.isfinite(scores)]
    if finite_scores.size == 0:
        return df

    cutoff = float(np.quantile(finite_scores, m_quantile))
    is_m = np.where(np.isfinite(scores), scores >= cutoff, False)

    updated = df["cell_cycle_phase"].to_numpy(dtype=object).copy()
    g2m_positions = np.flatnonzero(g2m_mask.to_numpy())
    updated[g2m_positions] = np.where(is_m, "M", "G2")
    df["cell_cycle_phase"] = updated
    return df


def attach_phases_to_results(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno: Any | None = None,
) -> None:
    """Sync computed phase and checkpoint columns into file_df, pheno.results.metadata, and properties."""
    cols_to_sync = [
        "onset_smooth_w20",
        "disappear_smooth_w20",
        "t_G1_S",
        "t_S_G2",
        "cell_cycle_phase",
    ]
    aligned = phase_df.reset_index(drop=True)

    if file_df is not None and len(file_df) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                file_df[col] = aligned[col].to_numpy()

    results = getattr(pheno, "results", None) if pheno is not None else None
    results_meta = getattr(results, "metadata", None) if results is not None else None

    if isinstance(results_meta, list) and len(results_meta) == len(aligned):
        for i, rec in enumerate(results_meta):
            if isinstance(rec, dict):
                row = aligned.iloc[i]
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
    elif hasattr(results_meta, "columns") and len(results_meta) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                results_meta[col] = aligned[col].to_numpy()

    props_df = getattr(results, "properties", None) if results is not None else None
    if isinstance(props_df, pd.DataFrame) and len(props_df) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                props_df[col] = aligned[col].to_numpy()


def refine_and_sync_g2_m(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno_obj: Any = None,
    images: Any = None,
    masks: Any = None,
    h2b_channel: int = 1,
    m_quantile: float = 0.70,
) -> pd.DataFrame:
    df = phase_df.copy().reset_index(drop=True)
    path_list = _extract_path_list(df, file_df, pheno_obj)
    if any(p is not None for p in path_list) and "Path" not in df.columns:
        df["Path"] = path_list

    mit_df = compute_h2b_mitotic_scores(
        phase_df=df,
        images=images,
        masks=masks,
        pheno=pheno_obj,
        h2b_channel=h2b_channel,
    )

    refined_df = refine_g2_m_phases(
        phase_df=df,
        mitotic_df=mit_df,
        m_quantile=m_quantile,
        force_resplit=True,
    )

    globals()["metadata_df"] = refined_df.copy()
    if (
        "results_df" in globals()
        and isinstance(globals()["results_df"], pd.DataFrame)
        and len(globals()["results_df"]) == len(refined_df)
    ):
        globals()["results_df"]["cell_cycle_phase"] = refined_df["cell_cycle_phase"].to_numpy()

    attach_phases_to_results(
        refined_df,
        file_df=file_df,
        pheno=pheno_obj,
    )
    return refined_df


def compute_fucci_phases(
    metadata_df: pd.DataFrame,
    onset_col: str = "fucci_label_0",
    disappear_col: str = "fucci_label_1",
    smooth_window: int = 20,
    threshold: float = 0.05,
    frame_stride: int = 1,
    images: Any | None = None,
    masks: Any | None = None,
    pheno: Any | None = None,
    h2b_channel: int = 1,
    mitotic_df: pd.DataFrame | None = None,
    m_quantile: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute smoothed FUCCI checkpoints, per-frame phases, and G2/M split."""
    if metadata_df.empty:
        return metadata_df.copy(), pd.DataFrame(columns=["track_id", "t_G1_S", "t_S_G2"])

    df = metadata_df.copy()
    df["_orig_order"] = np.arange(len(df))

    track_col = "track_id" if "track_id" in df.columns else None
    frame_col = "frame" if "frame" in df.columns else None

    if track_col is None:
        df["track_id"] = 0
        track_col = "track_id"
    if frame_col is None:
        df["frame"] = np.arange(len(df))
        frame_col = "frame"

    out_chunks: list[pd.DataFrame] = []
    checkpoint_rows: list[dict[str, Any]] = []

    for tid, grp in df.groupby(track_col, sort=False):
        g = grp.sort_values(frame_col, kind="mergesort").copy()
        frames = g[frame_col].to_numpy(dtype=np.int64)

        raw_onset = (
            g[onset_col].to_numpy(dtype=np.float64)
            if onset_col in g.columns
            else np.zeros(len(g), dtype=np.float64)
        )
        raw_disappear = (
            g[disappear_col].to_numpy(dtype=np.float64)
            if disappear_col in g.columns
            else np.ones(len(g), dtype=np.float64)
        )

        norm_onset = normalize_linear_01(raw_onset)
        norm_disappear = normalize_linear_01(raw_disappear)

        smooth_onset = smooth_moving_avg(norm_onset, window=smooth_window, stride=frame_stride)
        smooth_disappear = smooth_moving_avg(norm_disappear, window=smooth_window, stride=frame_stride)

        t_g1_s = find_onset_frame(smooth_onset, frames, threshold=threshold)
        t_s_g2 = find_disappearance_frame(smooth_disappear, frames, threshold=threshold)

        g["onset_smooth_w20"] = smooth_onset
        g["disappear_smooth_w20"] = smooth_disappear
        g["t_G1_S"] = t_g1_s
        g["t_S_G2"] = t_s_g2
        g["cell_cycle_phase"] = [
            classify_frame_phase(
                int(f),
                t_g1_s,
                t_s_g2,
                onset_val=float(o_val),
                disappear_val=float(d_val),
                threshold=threshold,
            )
            for f, o_val, d_val in zip(frames, smooth_onset, smooth_disappear)
        ]

        out_chunks.append(g)
        checkpoint_rows.append({"track_id": tid, "t_G1_S": t_g1_s, "t_S_G2": t_s_g2})

    phase_df = (
        pd.concat(out_chunks, ignore_index=False)
        .sort_values("_orig_order", kind="mergesort")
        .drop(columns=["_orig_order"])
        .reset_index(drop=True)
    )
    track_checkpoints_df = pd.DataFrame(checkpoint_rows)

    if mitotic_df is None:
        mitotic_df = compute_h2b_mitotic_scores(
            phase_df=phase_df,
            images=images,
            masks=masks,
            pheno=pheno,
            h2b_channel=h2b_channel,
        )

    phase_df = refine_g2_m_phases(
        phase_df=phase_df,
        mitotic_df=mitotic_df,
        m_quantile=m_quantile,
    )

    return phase_df, track_checkpoints_df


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
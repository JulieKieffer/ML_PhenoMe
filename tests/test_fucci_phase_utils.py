"""Tests for FUCCI phase classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ML_project_FUCCI.src.fucci_phase_utils import (
    classify_frame_phase,
    compute_fucci_phases,
    plot_track_signals,
    refine_and_sync_g2_m,
)


@pytest.mark.parametrize(
    ("label_0", "label_1", "phase", "event", "expected"),
    [
        (0.05, 0.50, "M", False, "M"),
        (0.051, 0.50, "M", False, "G1"),
        (0.50, 0.50, "G1", True, "S"),
        (0.50, 0.05, "S", False, "S"),
        (0.50, 0.049, "S", False, "G2"),
        (0.50, 0.05, "G2", False, "G2"),
        (0.50, 0.051, "G2", False, "M"),
        (np.nan, 0.20, "M", False, "unknown"),
    ],
)
def test_classify_frame_phase_from_fucci_label_thresholds(
    label_0: float, label_1: float, phase: str, event: bool, expected: str
) -> None:
    assert (
        classify_frame_phase(
            label_0,
            label_1,
            current_phase=phase,
            cdt1_is_maximum=event,
        )
        == expected
    )


def test_fucci_phases_follow_thresholds_and_label_1_maximum() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1] * 15,
            "frame": list(range(15)),
            "fucci_label_0": [
                0.00,
                0.06,
                0.08,
                0.06,
                0.06,
                0.06,
                0.06,
                0.06,
                0.06,
                0.06,
                0.00,
                0.06,
                0.06,
                0.06,
                0.06,
            ],
            "fucci_label_1": [
                0.00,
                0.40,
                0.30,
                0.30,
                0.50,
                0.40,
                0.06,
                0.04,
                0.02,
                0.06,
                0.00,
                0.40,
                0.50,
                0.005,
                0.06,
            ],
        }
    )

    phase_df, _ = compute_fucci_phases(
        metadata,
        geminin_col="fucci_label_0",
        cdt1_col="fucci_label_1",
        smooth_window=1,
    )

    assert phase_df["cell_cycle_phase"].tolist() == [
        "M",
        "G1",
        "G1",
        "G1",
        "S",
        "S",
        "S",
        "S",
        "G2",
        "M",
        "M",
        "G1",
        "S",
        "G2",
        "M",
    ]


@pytest.mark.parametrize(
    ("label_0", "expected"),
    [
        ([0.08, 0.07, 0.06], ["M", "M", "M"]),
        ([0.00, 0.06, 0.08], ["M", "G1", "S"]),
        ([0.06, 0.07, 0.08], ["M", "G1", "S"]),
    ],
)
def test_m_to_g1_requires_geminin_to_rise_above_threshold(
    label_0: list[float], expected: list[str]
) -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1] * len(label_0),
            "frame": list(range(len(label_0))),
            "fucci_label_0": label_0,
            "fucci_label_1": [0.10, 0.50, 0.50],
        }
    )

    phase_df, _ = compute_fucci_phases(
        metadata,
        geminin_col="fucci_label_0",
        cdt1_col="fucci_label_1",
        smooth_window=1,
    )

    assert phase_df["cell_cycle_phase"].tolist() == expected


def test_m_to_g1_requires_geminin_lower_than_cdt1() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1, 1],
            "frame": [0, 1],
            "fucci_label_0": [0.00, 0.06],
            "fucci_label_1": [0.50, 0.05],
        }
    )

    phase_df, _ = compute_fucci_phases(
        metadata,
        geminin_col="fucci_label_0",
        cdt1_col="fucci_label_1",
        smooth_window=1,
    )

    assert phase_df["cell_cycle_phase"].tolist() == ["M", "M"]


def test_checkpoints_follow_assigned_phase_transitions() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1] * 5,
            "frame": list(range(5)),
            "fucci_label_0": [0.00, 0.06, 0.08, 0.06, 0.06],
            "fucci_label_1": [0.00, 0.40, 0.50, 0.005, 0.06],
        }
    )

    phase_df, checkpoints = compute_fucci_phases(
        metadata,
        geminin_col="fucci_label_0",
        cdt1_col="fucci_label_1",
        smooth_window=1,
    )

    assert phase_df["cell_cycle_phase"].tolist() == ["M", "G1", "S", "G2", "M"]
    assert checkpoints.loc[0, "t_G1_S"] == 2
    assert checkpoints.loc[0, "t_S_G2"] == 3


def test_fucci_phase_transitions_are_not_overridden_by_h2b() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1, 1, 1, 1],
            "frame": [0, 1, 2, 3],
            "fucci_label_0": [0.00, 0.06, 0.08, 0.06],
            "fucci_label_1": [0.00, 0.40, 0.50, 0.005],
        }
    )

    phase_df, _ = compute_fucci_phases(
        metadata,
        geminin_col="fucci_label_0",
        cdt1_col="fucci_label_1",
        smooth_window=1,
    )
    assert phase_df["cell_cycle_phase"].tolist() == ["M", "G1", "S", "G2"]

    synced = refine_and_sync_g2_m(phase_df)
    assert synced["cell_cycle_phase"].tolist() == ["M", "G1", "S", "G2"]


def test_plot_track_signals_marks_phase_transitions_without_threshold() -> None:
    phase_df = pd.DataFrame(
        {
            "track_id": [1, 1, 1, 1, 1, 1],
            "frame": [0, 1, 2, 3, 4, 5],
            "cell_cycle_phase": ["M", "M", "G1", "S", "G2", "M"],
            "geminin_smooth_w20": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "cdt1_smooth_w20": [0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        }
    )

    fig = plot_track_signals(phase_df)

    assert [trace.name for trace in fig.data] == [
        "Geminin (green, signal 2)",
        "Cdt1 (red, signal 1)",
    ]
    assert [annotation.text for annotation in fig.layout.annotations] == [
        "M -> G1",
        "G1 -> S",
        "S -> G2",
        "G2 -> M",
    ]
    assert len(fig.layout.shapes) == 4

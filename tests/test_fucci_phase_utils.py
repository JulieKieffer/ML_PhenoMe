"""Tests for FUCCI phase classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Notebooks.tutorials.fucci_phase_utils import (
    classify_frame_phase,
    compute_fucci_phases,
    refine_and_sync_g2_m,
)


@pytest.mark.parametrize(
    ("label_0", "label_1", "expected"),
    [
        (0.49, 0.49, "M"),
        (0.50, 0.49, "M"),
        (0.69, 0.50, "G1"),
        (0.70, 0.051, "S"),
        (0.70, 0.05, "G2"),
        (0.90, 0.00, "G2"),
        (np.nan, 0.20, "unknown"),
    ],
)
def test_classify_frame_phase_from_fucci_label_thresholds(
    label_0: float, label_1: float, expected: str
) -> None:
    assert classify_frame_phase(label_0, label_1) == expected


def test_fucci_threshold_phases_are_not_overridden_by_h2b() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [1, 1, 1, 1],
            "frame": [0, 1, 2, 3],
            "fucci_label_0": [0.69, 0.69, 0.70, 0.70],
            "fucci_label_1": [0.49, 0.50, 0.051, 0.05],
        }
    )

    phase_df, _ = compute_fucci_phases(metadata, smooth_window=1)
    assert phase_df["cell_cycle_phase"].tolist() == ["M", "G1", "S", "G2"]

    synced = refine_and_sync_g2_m(phase_df)
    assert synced["cell_cycle_phase"].tolist() == ["M", "G1", "S", "G2"]

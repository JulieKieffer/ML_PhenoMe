from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ML_project_FUCCI.src.visualization_utils import (
    display_dataset_image,
    normalize_channel,
)


def test_fucci_overlay_shows_channel_1_in_green(monkeypatch) -> None:
    image = np.array(
        [
            [[0, 1], [2, 3]],
            [[3, 2], [1, 0]],
        ],
        dtype=np.float32,
    )
    monkeypatch.setattr(plt, "show", lambda: None)

    display_dataset_image(image, dataset_name="fucci")

    try:
        axes = plt.gcf().axes
        channel_0 = normalize_channel(image[0])
        channel_1 = normalize_channel(image[1])
        overlay = axes[2].images[0].get_array()
        np.testing.assert_array_equal(axes[0].images[0].get_array(), channel_0)
        np.testing.assert_array_equal(axes[1].images[0].get_array(), channel_1)
        assert axes[0].images[0].get_cmap().name == "gray"
        assert axes[1].images[0].get_cmap().name == "gray"
        np.testing.assert_array_equal(overlay[..., 0], channel_0)
        np.testing.assert_array_equal(
            overlay[..., 1],
            np.clip(channel_0 + channel_1, 0, 1),
        )
        np.testing.assert_array_equal(overlay[..., 2], channel_0)
    finally:
        plt.close("all")

# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics' metrics: what each gives for an image, and the channel means' own rules."""

from __future__ import annotations

import pytest
from PIL import Image

from tlc_plugin_image_metrics.metrics import ALL_METRIC_IDS, METRIC_BY_ID, compute_metrics_for_image

MEAN_RGB = ["mean_red", "mean_green", "mean_blue"]
# What each metric gives for _pattern(): a change to how a metric is computed changes none of them.
PATTERN = {
    "brightness": 124.28775,
    "overexposure": 0.5208333333333333,
    "underexposure": 2.083333333333333,
    "dynamic_range": 183.35448499999993,
    "sharpness": 815.0226151779169,
    "noise_estimate": 17.50526315789465,
    "edge_density": 41.66666666666667,
    "contrast": 55.92844037544017,
    "saturation": 169.73682438816442,
    "colorfulness": 140.04379580960847,
    "mean_red": 127.5,
    "mean_green": 126.5,
    "mean_blue": 104.58333333333333,
    "entropy": 6.869940560538112,
    "width": 16.0,
    "height": 12.0,
    "aspect_ratio": 1.3333,
    "area": 192.0,
}


def _pattern() -> Image.Image:
    """16 by 12 pixels of stripes and gradients, with some pixels near white and some near black."""
    img = Image.new("RGB", (16, 12))
    img.putdata([((x * 17) % 256, (y * 23) % 256, (x * y * 7 + 3 * x) % 256) for y in range(12) for x in range(16)])
    return img


def test_each_metric_gives_what_it_gave_for_a_pattern() -> None:
    assert list(PATTERN) == ALL_METRIC_IDS
    assert compute_metrics_for_image(_pattern(), ALL_METRIC_IDS) == pytest.approx(PATTERN, rel=1e-12)


def test_a_metric_alone_gives_what_it_gives_beside_the_others() -> None:
    for metric in ALL_METRIC_IDS:
        assert compute_metrics_for_image(_pattern(), [metric]) == pytest.approx({metric: PATTERN[metric]}, rel=1e-12)


@pytest.mark.parametrize("color", [(255, 0, 0), (10, 20, 30)])
def test_a_solid_image_gives_its_color(color: tuple[int, int, int]) -> None:
    results = compute_metrics_for_image(Image.new("RGB", (8, 6), color), MEAN_RGB)

    assert [results[mid] for mid in MEAN_RGB] == [float(c) for c in color]


def test_each_channel_is_averaged_over_every_pixel() -> None:
    img = Image.new("RGB", (2, 1))
    img.putpixel((0, 0), (0, 100, 255))
    img.putpixel((1, 0), (50, 0, 255))

    results = compute_metrics_for_image(img, MEAN_RGB)

    assert results == {"mean_red": 25.0, "mean_green": 50.0, "mean_blue": 255.0}


def test_a_grayscale_image_gives_three_equal_means() -> None:
    img = Image.new("L", (2, 1))
    img.putpixel((0, 0), 40)
    img.putpixel((1, 0), 80)

    results = compute_metrics_for_image(img, MEAN_RGB)

    assert results == {"mean_red": 60.0, "mean_green": 60.0, "mean_blue": 60.0}


def test_the_means_are_listed_under_color() -> None:
    assert [METRIC_BY_ID[mid].category for mid in MEAN_RGB] == ["Color", "Color", "Color"]

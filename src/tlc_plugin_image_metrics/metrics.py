# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image quality metrics for ML training data analysis.

Each metric is a pure function that takes a PIL Image (RGB) and returns a float.
Metrics are grouped into categories for UI presentation.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class MetricDef:
    """Definition of a single image quality metric."""

    id: str
    name: str
    description: str
    category: str
    unit: str = ""
    #: One of the metrics a quick start selects (Recommended, and the default of a request).
    recommended: bool = False


#: A pixel brighter than this (0-255) is near white: Overexposure counts them.
OVEREXPOSED_ABOVE = 240
#: A pixel darker than this (0-255) is near black: Underexposure counts them.
UNDEREXPOSED_BELOW = 15
#: A pixel whose edge filter response (0-255) is above this is an edge: Edge Density counts them.
EDGE_ABOVE = 30

# ---------------------------------------------------------------------------
# Metric definitions — order matters for UI
# ---------------------------------------------------------------------------

METRICS: list[MetricDef] = [
    # ── Brightness & Exposure ──
    MetricDef(
        id="brightness",
        name="Brightness",
        description="Mean luminance (0-255). Detects over/underexposed images that can confuse models.",
        category="Brightness & Exposure",
        recommended=True,
    ),
    MetricDef(
        id="overexposure",
        name="Overexposure",
        description=f"Fraction of near-white pixels (>{OVEREXPOSED_ABOVE}). "
        "High values indicate washed-out images with lost detail.",
        category="Brightness & Exposure",
        unit="%",
    ),
    MetricDef(
        id="underexposure",
        name="Underexposure",
        description=f"Fraction of near-black pixels (<{UNDEREXPOSED_BELOW}). "
        "High values indicate dark images where features are hidden.",
        category="Brightness & Exposure",
        unit="%",
    ),
    MetricDef(
        id="dynamic_range",
        name="Dynamic Range",
        description="Difference between 95th and 5th percentile intensity. Low range means flat, low-contrast images.",
        category="Brightness & Exposure",
    ),
    # ── Sharpness & Noise ──
    MetricDef(
        id="sharpness",
        name="Sharpness",
        description="Laplacian variance — measures edge strength. "
        "Low values indicate blurry images that hurt model performance.",
        category="Sharpness & Noise",
        recommended=True,
    ),
    MetricDef(
        id="noise_estimate",
        name="Noise Estimate",
        description="Estimated sensor noise via median absolute deviation. High noise degrades feature extraction.",
        category="Sharpness & Noise",
        recommended=True,
    ),
    MetricDef(
        id="edge_density",
        name="Edge Density",
        description="Fraction of pixels that are edges. Useful for detecting overly simple or overly complex scenes.",
        category="Sharpness & Noise",
        unit="%",
    ),
    # ── Color ──
    MetricDef(
        id="contrast",
        name="Contrast",
        description="Standard deviation of luminance. Low contrast images lack visual discriminability.",
        category="Color",
        recommended=True,
    ),
    MetricDef(
        id="saturation",
        name="Saturation",
        description="Mean HSV saturation (0-255). Low saturation often means grayscale or washed-out color.",
        category="Color",
        recommended=True,
    ),
    MetricDef(
        id="colorfulness",
        name="Colorfulness",
        description="Hasler & Süsstrunk colorfulness metric. Quantifies how vivid and varied the colors are.",
        category="Color",
    ),
    MetricDef(
        id="mean_red",
        name="Mean Red",
        description="Mean of the red channel (0-255). Next to green and blue, reveals color casts "
        "and images saved in BGR order.",
        category="Color",
    ),
    MetricDef(
        id="mean_green",
        name="Mean Green",
        description="Mean of the green channel (0-255). Next to red and blue, reveals color casts "
        "such as green-tinted lighting.",
        category="Color",
    ),
    MetricDef(
        id="mean_blue",
        name="Mean Blue",
        description="Mean of the blue channel (0-255). Next to red and green, reveals color casts "
        "such as an underwater tint.",
        category="Color",
    ),
    # ── Information ──
    MetricDef(
        id="entropy",
        name="Entropy",
        description="Shannon entropy of the grayscale histogram. Higher entropy = more information content.",
        category="Information",
        unit="bits",
        recommended=True,
    ),
    # ── Geometry ──
    MetricDef(
        id="width",
        name="Width",
        description="Image width in pixels. Useful for finding images that differ from the expected resolution.",
        category="Geometry",
        unit="px",
    ),
    MetricDef(
        id="height",
        name="Height",
        description="Image height in pixels. Useful for finding images that differ from the expected resolution.",
        category="Geometry",
        unit="px",
    ),
    MetricDef(
        id="aspect_ratio",
        name="Aspect Ratio",
        description="Width / height. Extreme ratios may need special padding/cropping during training.",
        category="Geometry",
    ),
    MetricDef(
        id="area",
        name="Area",
        description="Total pixel count (width × height). Useful for finding unusually small or large images.",
        category="Geometry",
        unit="px",
    ),
]

METRIC_BY_ID: dict[str, MetricDef] = {m.id: m for m in METRICS}
ALL_METRIC_IDS: list[str] = [m.id for m in METRICS]
RECOMMENDED: list[str] = [m.id for m in METRICS if m.recommended]


# ---------------------------------------------------------------------------
# Compute functions — one per metric, all take PIL Image (RGB) + numpy array
# ---------------------------------------------------------------------------


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 array to grayscale float64."""
    gray: np.ndarray = np.dot(rgb[..., :3].astype(np.float64), [0.2989, 0.5870, 0.1140])
    return gray


def compute_brightness(gray: np.ndarray, **_: Any) -> float:
    """Mean luminance 0-255."""
    return float(np.mean(gray))


def compute_overexposure(gray: np.ndarray, **_: Any) -> float:
    """The percentage of pixels brighter than :data:`OVEREXPOSED_ABOVE`."""
    return float(np.mean(gray > OVEREXPOSED_ABOVE) * 100)


def compute_underexposure(gray: np.ndarray, **_: Any) -> float:
    """The percentage of pixels darker than :data:`UNDEREXPOSED_BELOW`."""
    return float(np.mean(gray < UNDEREXPOSED_BELOW) * 100)


def compute_dynamic_range(gray: np.ndarray, **_: Any) -> float:
    """95th - 5th percentile of grayscale intensity."""
    p5, p95 = np.percentile(gray, [5, 95])
    return float(p95 - p5)


def _laplacian(gray: np.ndarray) -> np.ndarray:
    """The 3x3 Laplacian of ``gray`` ([[0,1,0],[1,-4,1],[0,1,0]]), convolved with numpy, the edges padded with their
    own values."""
    padded = np.pad(gray, 1, mode="edge")
    lap: np.ndarray = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4.0 * padded[1:-1, 1:-1]
    )
    return lap


def compute_sharpness(laplacian: np.ndarray, **_: Any) -> float:
    """Laplacian variance — higher = sharper."""
    return float(np.var(laplacian))


def compute_noise_estimate(laplacian: np.ndarray, **_: Any) -> float:
    """Noise estimate via the median absolute deviation of the Laplacian."""
    # Robust noise estimate: sigma ≈ MAD / 0.6745
    mad = float(np.median(np.abs(laplacian - np.median(laplacian))))
    return mad / 0.6745 if mad > 0 else 0.0


def compute_edge_density(img: Image.Image, **_: Any) -> float:
    """Fraction of edge pixels (percent) using PIL FIND_EDGES."""
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    return float(np.mean(np.array(edges) > EDGE_ABOVE) * 100)


def compute_contrast(gray: np.ndarray, **_: Any) -> float:
    """Standard deviation of grayscale intensity."""
    return float(np.std(gray))


def compute_saturation(rgb: np.ndarray, **_: Any) -> float:
    """Mean saturation in HSV space (0-255)."""
    # Fast vectorized RGB→S conversion
    r, g, b = rgb[..., 0].astype(np.float64), rgb[..., 1].astype(np.float64), rgb[..., 2].astype(np.float64)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    # S = delta / cmax where cmax > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        sat = np.where(cmax > 0, delta / cmax, 0.0)
    return float(np.mean(sat) * 255)


def compute_colorfulness(rgb: np.ndarray, **_: Any) -> float:
    """Hasler & Süsstrunk colorfulness metric."""
    r, g, b = rgb[..., 0].astype(np.float64), rgb[..., 1].astype(np.float64), rgb[..., 2].astype(np.float64)
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_rg = float(np.std(rg))
    std_yb = float(np.std(yb))
    mean_rg = float(np.mean(rg))
    mean_yb = float(np.mean(yb))
    std_root = math.sqrt(std_rg**2 + std_yb**2)
    mean_root = math.sqrt(mean_rg**2 + mean_yb**2)
    return std_root + 0.3 * mean_root


def compute_mean_red(rgb: np.ndarray, **_: Any) -> float:
    """Mean of the red channel (0-255)."""
    return float(np.mean(rgb[..., 0]))


def compute_mean_green(rgb: np.ndarray, **_: Any) -> float:
    """Mean of the green channel (0-255)."""
    return float(np.mean(rgb[..., 1]))


def compute_mean_blue(rgb: np.ndarray, **_: Any) -> float:
    """Mean of the blue channel (0-255)."""
    return float(np.mean(rgb[..., 2]))


def compute_entropy(gray: np.ndarray, **_: Any) -> float:
    """Shannon entropy (bits) of the grayscale histogram."""
    hist, _edges = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist[hist > 0]
    p = hist / hist.sum()
    return float(-np.sum(p * np.log2(p)))


def compute_width(img: Image.Image, **_: Any) -> float:
    """Image width in pixels."""
    return float(img.size[0])


def compute_height(img: Image.Image, **_: Any) -> float:
    """Image height in pixels."""
    return float(img.size[1])


def compute_aspect_ratio(img: Image.Image, **_: Any) -> float:
    """Width / height."""
    w, h = img.size
    return round(w / h, 4) if h > 0 else 0.0


def compute_area(img: Image.Image, **_: Any) -> float:
    """Total pixel count."""
    w, h = img.size
    return float(w * h)


# Each metric's function is compute_<id>: a metric without one fails at import.
_COMPUTE_FNS: dict[str, Any] = {m.id: globals()[f"compute_{m.id}"] for m in METRICS}
# The metrics that read the Laplacian, from their functions' parameters: it is computed once, for them alone.
_READ_LAPLACIAN = {mid for mid, fn in _COMPUTE_FNS.items() if "laplacian" in inspect.signature(fn).parameters}


def compute_metrics_for_image(
    img: Image.Image,
    metric_ids: list[str],
) -> dict[str, float]:
    """Compute requested metrics for a single PIL Image.

    Converts to numpy once and reuses arrays across all metrics; the Laplacian only when a metric reads it.

    Args:
        img: PIL Image in RGB mode.
        metric_ids: List of metric IDs to compute.

    Returns:
        Dict mapping metric_id → float value.

    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    rgb = np.array(img)
    gray = _to_gray(rgb)
    laplacian = _laplacian(gray) if _READ_LAPLACIAN.intersection(metric_ids) else None

    results: dict[str, float] = {}
    for mid in metric_ids:
        try:
            results[mid] = _COMPUTE_FNS[mid](img=img, gray=gray, rgb=rgb, laplacian=laplacian)
        except Exception:
            results[mid] = float("nan")
    return results

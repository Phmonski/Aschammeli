"""Cartographic range guides and deterministic, multiscale inferred relief.

Coordinates are normalized positions on map/weltkarte.jpg (x right, y down).
These are hand-interpreted range axes, NOT surveyed heights. The watercolor
map corroborates broad mountain/lowland placement; SVG footprints register it.
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

# name, guide points on weltkarte.jpg, width in model units, relative summit.
WORLD_RANGES = [
    ("Byd Gawr", [(0.30, 0.015), (0.38, 0.022), (0.46, 0.020)], 1.3, 0.65),
    ("Tuomela", [(0.57, 0.025), (0.65, 0.023), (0.73, 0.026)], 1.1, 0.58),
    ("Wyddfa", [(0.326, 0.146), (0.350, 0.163), (0.368, 0.157)], 0.70, 0.73),
    ("Penprydyn", [(0.417, 0.133), (0.428, 0.155), (0.440, 0.165)], 0.65, 0.70),
    ("Penganion", [(0.301, 0.235), (0.335, 0.241), (0.368, 0.259)], 0.68, 0.75),
    ("Atross", [(0.294, 0.283), (0.310, 0.304), (0.344, 0.321)], 0.75, 0.78),
    ("Offa", [(0.379, 0.291), (0.398, 0.292)], 0.44, 0.64),
    (
        "Erainn western ranges",
        [(0.262, 0.350), (0.282, 0.385), (0.304, 0.413)],
        0.55,
        0.68,
    ),
    ("Melgar", [(0.390, 0.357), (0.415, 0.364), (0.445, 0.377)], 0.60, 0.75),
    ("Nyktoros", [(0.412, 0.407), (0.399, 0.428), (0.407, 0.458)], 0.48, 0.71),
    (
        "Waeland",
        [(0.548, 0.170), (0.534, 0.201), (0.519, 0.240), (0.500, 0.271)],
        0.75,
        0.80,
    ),
    ("Pelogora", [(0.626, 0.275), (0.641, 0.279)], 0.52, 0.58),
    (
        "Adlivun-Berekije",
        [(0.782, 0.207), (0.772, 0.248), (0.763, 0.292), (0.742, 0.326)],
        0.92,
        0.86,
    ),
    (
        "Erlikul-Demawend",
        [
            (0.742, 0.326),
            (0.717, 0.373),
            (0.702, 0.433),
            (0.690, 0.483),
            (0.681, 0.535),
            (0.667, 0.572),
            (0.700, 0.624),
        ],
        1.10,
        0.94,
    ),
    (
        "Demawend western spur",
        [(0.676, 0.575), (0.647, 0.597), (0.625, 0.602)],
        0.72,
        0.77,
    ),
    (
        "Pan-Ku-Tan",
        [
            (0.777, 0.322),
            (0.791, 0.365),
            (0.782, 0.433),
            (0.770, 0.500),
            (0.768, 0.555),
            (0.775, 0.619),
        ],
        0.78,
        1.0,
    ),
    (
        "KanThaiPan eastern hills",
        [(0.848, 0.553), (0.839, 0.607), (0.831, 0.666)],
        0.60,
        0.48,
    ),
    ("Meru", [(0.574, 0.718), (0.604, 0.710), (0.631, 0.727)], 0.83, 0.85),
    (
        "Himla",
        [(0.699, 0.721), (0.716, 0.754), (0.730, 0.788), (0.721, 0.823)],
        0.92,
        0.93,
    ),
    ("Kaf", [(0.304, 0.512), (0.340, 0.540), (0.382, 0.564)], 0.65, 0.74),
    ("Mokattam", [(0.369, 0.749), (0.357, 0.794), (0.349, 0.836)], 0.73, 0.78),
    ("Dogon", [(0.246, 0.855), (0.274, 0.869), (0.296, 0.878)], 0.58, 0.69),
    ("Jacatzam", [(0.064, 0.505), (0.086, 0.498), (0.105, 0.506)], 0.62, 0.72),
    (
        "Chimalicua",
        [(0.042, 0.549), (0.051, 0.578), (0.078, 0.601), (0.107, 0.596)],
        0.65,
        0.77,
    ),
    ("Feuerinseln", [(0.140, 0.681), (0.150, 0.727), (0.168, 0.755)], 0.45, 0.63),
]


def smooth_noise(shape, sigma, seed):
    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(
        rng.normal(size=shape), sigma=max(0.7, sigma), mode="reflect"
    )
    return np.tanh(noise / max(float(noise.std()) * 1.7, 1e-8))


def ridge_surface(x, y, line_x, line_y, width, peak, dx, seed=1729):
    # Work only near the range; avoid millions of distant ocean cells per guide.
    near = (
        (x >= min(line_x) - 5 * width)
        & (x <= max(line_x) + 5 * width)
        & (y >= min(line_y) - 5 * width)
        & (y <= max(line_y) + 5 * width)
    )
    rows, cols = np.where(near)
    result = np.zeros_like(x, dtype=np.float32)
    if not rows.size:
        return result
    region = np.s_[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    result[region] = _ridge_dense(
        x[region], y[region], line_x, line_y, width, peak, dx, seed
    )
    return result


def _ridge_dense(x, y, line_x, line_y, width, peak, dx, seed=1729):
    """Continuous range with tapered ends, irregular crest and connected foothills."""
    points = np.column_stack((line_x, line_y))
    segment = np.hypot(*np.diff(points, axis=0).T)
    keep = np.r_[True, segment > 1e-8]
    points = points[keep]
    if len(points) < 2:
        return np.zeros_like(x, dtype=np.float32)
    distance = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    t = np.linspace(0, distance[-1], max(12, int(distance[-1] / dx) * 2))
    curve = PchipInterpolator(distance, points, axis=0)(t)
    # Low-amplitude domain warping breaks straight, tube-like ridges without
    # moving the mountain belt out of the map's placement guide.
    warp1 = smooth_noise(x.shape, width / dx, seed)
    warp2 = smooth_noise(x.shape, width / dx, seed + 1)
    xx, yy = x + 0.18 * width * warp1, y + 0.18 * width * warp2
    d2 = np.full(x.shape, np.inf)
    for start, end in zip(curve[:-1], curve[1:]):
        vx, vy = end - start
        u = np.clip(
            ((xx - start[0]) * vx + (yy - start[1]) * vy) / (vx * vx + vy * vy + 1e-12),
            0,
            1,
        )
        d2 = np.minimum(
            d2, (xx - start[0] - u * vx) ** 2 + (yy - start[1] - u * vy) ** 2
        )
    dist = np.sqrt(d2)
    crest = np.exp(-1.6 * (dist / width) ** 1.6)
    foothills = 0.16 * np.exp(-0.55 * (dist / width) ** 1.4)
    detail = smooth_noise(x.shape, max(0.7, 0.22 * width / dx), seed + 2)
    broad = smooth_noise(x.shape, max(1.0, 0.75 * width / dx), seed + 3)
    # Correlated summit clusters and finer incised valleys interrupt constant
    # height crests. Their amplitude fades into the foothills.
    summit = 0.72 + 0.23 * broad + 0.12 * (1 - np.abs(detail))
    envelope = (crest + foothills) * summit
    envelope /= max(float(envelope.max()), 1e-8)
    return (peak * envelope).astype(np.float32)


def world_relief(x, y, land, dx, footprint, transform, seed, detailed_names=()):
    xx, yy = np.meshgrid(x, y)
    inland = ndimage.distance_transform_edt(land) * dx
    lowland = (0.025 + 0.025 * (smooth_noise(land.shape, 3 / dx, seed) + 1)) * (
        1 - np.exp(-inland / 0.8)
    )
    elevation = lowland.copy()
    p = np.asarray(footprint)
    detailed_replacements = {
        "alba": {"Penganion", "Atross", "Offa"},
        "chryseia": {"Melgar", "Nyktoros"},
        "moravod": {"Pelogora"},
        "waeland": {"Waeland"},
        "kanthaipan": {"Pan-Ku-Tan"},
    }
    replaced = set().union(
        *(detailed_replacements.get(name, set()) for name in detailed_names)
    )
    for i, (name, points, width, peak) in enumerate(WORLD_RANGES):
        if name in replaced:
            continue
        uv = np.asarray(points)
        svg = p[0] + uv[:, 0, None] * (p[1] - p[0]) + uv[:, 1, None] * (p[3] - p[0])
        lx, ly = transform.svg_to_world(svg[:, 0], svg[:, 1])
        mountain = ridge_surface(xx, yy, lx, ly, width, peak, dx, seed + 10 * i)
        elevation = np.maximum(elevation, mountain)
    taper = 1 - np.exp(-inland / 0.35)
    elevation = np.where(land, elevation * taper, 0)
    # Exact shape and height are invented; confidence reflects placement only.
    confidence = np.where(land, 0.35 + 0.25 * np.minimum(elevation / 0.6, 1), 0.98)
    return elevation.astype(np.float32), confidence.astype(np.float32)

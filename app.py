"""Fractal Vision - crack inspection assistant (demonstration prototype).

Pipeline
    photo -> grayscale + noise reduction -> line (ridge) map -> binary mask
    -> local box-counting fractal-dimension map -> candidate regions
    -> crack-like shape filters -> verdict (PASS / REVIEW / DEFECT)

Requirements: streamlit>=1.40, numpy, pandas, pillow, scipy
Run:          streamlit run app.py
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi

EIGHT = np.ones((3, 3), dtype=int)  # 8-connectivity structure for ndi.label


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    # preprocessing
    max_side: int = 1000          # long side is limited to this (px)
    blur: float = 1.5             # Gaussian sigma before line detection
    # line detection
    line_type: str = "dark"       # "dark", "bright" or "both"
    bg_sigma: float = 12.0        # scale of the local background estimate
    ridge_z: float = 4.0          # line strength in robust sigmas (seed threshold)
    suppress_texture: bool = True # remove strongly oriented texture (brushing)
    texture_len: float = 25.0     # smoothing length along the texture axis (px)
    min_noise_pixels: int = 20    # drop tiny isolated components
    max_line_fraction: float = 0.06  # busy-surface guard: max share of line pixels
    max_spread: float = 0.6       # ...and only if lines are spread over this much of the image
    # region of interest (fractions of the image that are cut away)
    crop_left: float = 0.0
    crop_top: float = 0.0
    crop_right: float = 0.0
    crop_bottom: float = 0.0
    # fractal analysis
    window: int = 96
    step: int = 48
    fd_threshold: float = 1.15
    # crack-like filters
    min_region_pixels: int = 60
    min_elongation: float = 2.5
    min_length: float = 20.0      # px, short fragments are not cracks
    max_thickness: float = 12.0   # px, typical local line width
    min_contrast: float = 0.08    # 0..1 gray-level difference vs surroundings


def params_from_dict(d: dict) -> Params:
    names = {f.name for f in fields(Params)}
    return Params(**{k: v for k, v in d.items() if k in names})


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def load_image(data: bytes, max_side: int) -> Image.Image:
    """Decode, fix EXIF orientation, convert to RGB and limit the size."""
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def to_gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def crop_box(width: int, height: int, p: Params) -> tuple[int, int, int, int]:
    left = int(width * p.crop_left)
    top = int(height * p.crop_top)
    right = width - int(width * p.crop_right)
    bottom = height - int(height * p.crop_bottom)
    if right - left < 64 or bottom - top < 64:      # never crop to nothing
        return 0, 0, width, height
    return left, top, right, bottom


def prepare_image(data: bytes, p: Params) -> Image.Image:
    """Load, limit the size and cut away everything outside the region of interest."""
    image = load_image(data, p.max_side)
    return image.crop(crop_box(image.width, image.height, p))


# ----------------------------------------------------------------------------
# Line detection
# ----------------------------------------------------------------------------
def ridge_response(smooth: np.ndarray, bg_sigma: float, line_type: str) -> np.ndarray:
    """Positive where a thin line is darker/brighter than its local background."""
    background = ndi.gaussian_filter(smooth, bg_sigma)
    dark = background - smooth
    if line_type == "dark":
        return dark
    if line_type == "bright":
        return -dark
    return np.abs(dark)


def suppress_oriented_texture(
    smooth: np.ndarray, length: float, ratio: float = 2.5
) -> tuple[np.ndarray, str]:
    """Remove brushed/machined texture that is constant along one axis.

    The dominant direction is found from the gradient energy. Anything that stays
    almost constant along that direction over `length` px (long parallel streaks)
    is subtracted; features that change along it, such as cracks, remain.
    """
    gy, gx = np.gradient(smooth)
    energy_x = float(np.mean(gx ** 2)) + 1e-12
    energy_y = float(np.mean(gy ** 2)) + 1e-12
    if energy_y / energy_x >= ratio:           # horizontal streaks
        return smooth - ndi.gaussian_filter(smooth, (0.0, length)), "horizontal"
    if energy_x / energy_y >= ratio:           # vertical streaks
        return smooth - ndi.gaussian_filter(smooth, (length, 0.0)), "vertical"
    return smooth, "none"


def line_spread(mask: np.ndarray, cell: int = 32) -> float:
    """Share of image cells that contain any line pixel.

    Texture is spread over the whole image; a crack, however dense, stays local.
    """
    height, width = mask.shape
    h, w = (height // cell) * cell, (width // cell) * cell
    if h == 0 or w == 0:
        return float(mask.any())
    cells = mask[:h, :w].reshape(h // cell, cell, w // cell, cell).any(axis=(1, 3))
    return float(cells.mean())


def is_busy(mask: np.ndarray, p: Params) -> bool:
    return bool(mask.mean() > p.max_line_fraction and line_spread(mask) > p.max_spread)


def hysteresis(z: np.ndarray, high: float, low: float) -> np.ndarray:
    """Keep weak line pixels only if they connect to a strong one."""
    weak = z > low
    labels, count = ndi.label(weak, structure=EIGHT)
    if count == 0:
        return weak
    seeds = np.unique(labels[z > high])
    seeds = seeds[seeds > 0]
    return np.isin(labels, seeds)


def robust_z(values: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """Normalise by a robust noise scale so thresholds transfer between photos.

    The floor stops an almost perfectly flat image from amplifying sensor noise.
    """
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return (values - median) / max(mad, floor)


def remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    labels, count = ndi.label(mask, structure=EIGHT)
    if count == 0:
        return mask.astype(bool)
    sizes = ndi.sum(mask, labels, index=np.arange(1, count + 1))
    keep_ids = 1 + np.flatnonzero(sizes >= min_pixels)
    return np.isin(labels, keep_ids)


# ----------------------------------------------------------------------------
# Fractal analysis
# ----------------------------------------------------------------------------
def box_counting_dimension(
    patch: np.ndarray,
    scales: tuple[int, ...] = (2, 4, 8, 16, 32),
) -> float:
    """Box-counting dimension of a binary patch (slope of ln N vs ln 1/s)."""
    if patch.sum() < 10:
        return 0.0

    height, width = patch.shape
    log_inv, log_count = [], []
    for s in scales:
        if s > min(height, width) // 2:
            break
        h, w = (height // s) * s, (width // s) * s
        blocks = patch[:h, :w].reshape(h // s, s, w // s, s).any(axis=(1, 3))
        occupied = int(blocks.sum())
        if occupied == 0:
            continue
        log_inv.append(np.log(1.0 / s))
        log_count.append(np.log(occupied))

    if len(log_inv) < 3:
        return 0.0
    slope, _ = np.polyfit(log_inv, log_count, 1)
    return float(slope)


def window_starts(length: int, window: int, step: int) -> list[int]:
    """Window origins that also cover the last strip of the image."""
    last = max(length - window, 0)
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def local_fractal_map(mask: np.ndarray, window: int, step: int) -> np.ndarray:
    height, width = mask.shape
    fd_map = np.zeros((height, width), dtype=np.float32)
    for y in window_starts(height, window, step):
        for x in window_starts(width, window, step):
            fd = box_counting_dimension(mask[y:y + window, x:x + window])
            region = fd_map[y:y + window, x:x + window]
            np.maximum(region, fd, out=region)
    return fd_map


# ----------------------------------------------------------------------------
# Region analysis
# ----------------------------------------------------------------------------
def region_shape(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float, float]:
    """Return (length, elongation, mean thickness) from principal axes (PCA).

    Unlike a bounding box this does not depend on the crack orientation.
    """
    area = len(ys)
    if area < 3:
        return 0.0, 1.0, float(area)
    cov = np.cov(np.vstack([ys, xs]))
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    major = max(eig[0], 1e-6)
    minor = max(eig[1], 1e-6)
    length = float(np.sqrt(12.0 * major))           # extent of a uniform segment
    elongation = float(min(np.sqrt(major / minor), 99.0))
    thickness = area / max(length, 1.0)
    return length, elongation, float(thickness)


def region_contrast(
    smooth: np.ndarray,
    labels: np.ndarray,
    label_id: int,
    slices: tuple[slice, slice],
    line_type: str,
    pad: int = 8,
) -> float:
    """Median gray difference between a region and its immediate surroundings."""
    height, width = smooth.shape
    y0 = max(slices[0].start - pad, 0)
    y1 = min(slices[0].stop + pad, height)
    x0 = max(slices[1].start - pad, 0)
    x1 = min(slices[1].stop + pad, width)

    inside = labels[y0:y1, x0:x1] == label_id
    near = ndi.binary_dilation(inside, iterations=3)
    ring = near & ~inside
    if not inside.any() or not ring.any():
        return 0.0

    box = smooth[y0:y1, x0:x1]
    diff = float(np.median(box[ring]) - np.median(box[inside]))  # >0: dark line
    if line_type == "dark":
        return max(diff, 0.0)
    if line_type == "bright":
        return max(-diff, 0.0)
    return abs(diff)


def analyze_regions(
    mask: np.ndarray,
    fd_map: np.ndarray,
    smooth: np.ndarray,
    p: Params,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Group high-FD mask pixels into regions and apply the crack-like filters."""
    suspicious = mask & (fd_map >= p.fd_threshold)
    labels, count = ndi.label(suspicious, structure=EIGHT)
    slices_all = ndi.find_objects(labels)

    flagged = np.zeros(mask.shape, dtype=bool)
    rejected = np.zeros(mask.shape, dtype=bool)
    regions: list[dict] = []

    for label_id, slices in enumerate(slices_all, start=1):
        if slices is None:
            continue
        sub = labels[slices] == label_id
        ys, xs = np.nonzero(sub)
        area = len(ys)
        if area < p.min_region_pixels:
            continue
        ys = ys + slices[0].start
        xs = xs + slices[1].start

        length, elongation, _ = region_shape(ys, xs)
        padded = np.pad(sub, 1)
        dist = ndi.distance_transform_edt(padded)[padded]
        # Typical local line width. Unlike area/length this stays correct for
        # branched cracks, whose length is under-estimated by the principal axis.
        thickness = max(1.0, 2.0 * float(np.percentile(dist, 90)))
        contrast = region_contrast(smooth, labels, label_id, slices, p.line_type)
        passes = (
            elongation >= p.min_elongation
            and length >= p.min_length
            and thickness <= p.max_thickness
            and contrast >= p.min_contrast
        )

        (flagged if passes else rejected)[ys, xs] = True
        regions.append(
            {
                "Region": len(regions) + 1,
                "X": int(xs.min()),
                "Y": int(ys.min()),
                "Width": int(xs.max() - xs.min() + 1),
                "Height": int(ys.max() - ys.min() + 1),
                "Pixels": int(area),
                "Length px": round(length, 1),
                "Thickness px": round(thickness, 1),
                "Max FD": round(float(fd_map[ys, xs].max()), 3),
                "Elongation": round(elongation, 2),
                "Contrast": round(contrast, 3),
                "Decision": (
                    "Suspicious crack-like region" if passes else "Rejected by filters"
                ),
            }
        )

    return regions, flagged, rejected


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------
def verdict_from_regions(regions: list[dict], busy: bool = False) -> str:
    """PASS / REVIEW / DEFECT. A busy surface never gives an automatic DEFECT:
    too many line-like structures make the automatic decision unreliable."""
    if any(r["Decision"] == "Suspicious crack-like region" for r in regions):
        return "REVIEW" if busy else "DEFECT"
    if regions:
        return "REVIEW"
    return "PASS"


def analyze_image(image: Image.Image, p: Params) -> dict:
    gray = to_gray(image)
    smooth = ndi.gaussian_filter(gray, p.blur) if p.blur > 0 else gray

    texture = "none"
    detail = smooth
    if p.suppress_texture:
        detail, texture = suppress_oriented_texture(smooth, p.texture_len)

    ridge = ridge_response(detail, p.bg_sigma, p.line_type)
    z = robust_z(ridge)
    high = p.ridge_z
    raw_mask = hysteresis(z, high, max(1.5, 0.5 * high))
    busy = is_busy(raw_mask, p)
    # Busy surface (grain, concrete, dirt): raise the thresholds until the line
    # density is plausible for a few cracks instead of a texture.
    while is_busy(raw_mask, p) and high < 16:
        high *= 1.15
        raw_mask = hysteresis(z, high, max(1.5, 0.5 * high))
    mask = remove_small_components(raw_mask, p.min_noise_pixels)

    fd_map = local_fractal_map(mask, p.window, p.step)
    regions, flagged, rejected = analyze_regions(mask, fd_map, smooth, p)

    return {
        "mask": mask,
        "raw_pixels": int(raw_mask.sum()),
        "busy": bool(busy),
        "effective_threshold": round(float(high), 2),
        "texture": texture,
        "fd_map": fd_map,
        "regions": regions,
        "flagged": flagged,
        "rejected": rejected,
        "verdict": verdict_from_regions(regions, busy),
    }


@st.cache_data(show_spinner=False, max_entries=64)
def analyze_cached(data: bytes, params: dict) -> dict:
    p = params_from_dict(params)
    image = prepare_image(data, p)
    result = analyze_image(image, p)
    result["size"] = image.size
    return result


# ----------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------
def create_overlay(
    image: Image.Image,
    result: dict,
    show_rejected: bool = True,
    show_fd_heat: bool = False,
) -> Image.Image:
    base = image.convert("RGBA")
    layer = np.zeros((base.height, base.width, 4), dtype=np.uint8)

    if show_fd_heat:
        heat = np.clip((result["fd_map"] - 1.0) / 1.0, 0, 1)
        layer[..., 0] = 59
        layer[..., 1] = 130
        layer[..., 2] = 246
        layer[..., 3] = (heat * 90).astype(np.uint8)

    if show_rejected:
        rej = ndi.binary_dilation(result["rejected"], iterations=1)
        layer[rej] = [245, 158, 11, 170]

    flag = ndi.binary_dilation(result["flagged"], iterations=1)
    layer[flag] = [239, 68, 68, 210]

    out = Image.alpha_composite(base, Image.fromarray(layer, "RGBA")).convert("RGB")

    draw = ImageDraw.Draw(out)
    for r in result["regions"]:
        is_flag = r["Decision"] == "Suspicious crack-like region"
        if not is_flag and not show_rejected:
            continue
        colour = (239, 68, 68) if is_flag else (245, 158, 11)
        box = (
            r["X"] - 4,
            r["Y"] - 4,
            r["X"] + r["Width"] + 4,
            r["Y"] + r["Height"] + 4,
        )
        draw.rectangle(box, outline=colour, width=2)
        draw.text((box[0] + 3, max(box[1] - 12, 0)), str(r["Region"]), fill=colour)
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    def ratio(a: int, b: int) -> float | None:
        return a / b if b > 0 else None

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "Precision": precision,
        "Recall": recall,
        "False-positive rate": ratio(fp, fp + tn),
        "F1": f1,
    }


def fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


# ----------------------------------------------------------------------------
# Demo images (synthetic, for first-time exploration only)
# ----------------------------------------------------------------------------
def make_synthetic(
    seed: int,
    textured: bool,
    crack: bool,
    size: int = 384,
    crack_depth: float = 0.35,
    texture_amp: float = 0.06,
    vertical: bool = False,
    rough: bool = False,
) -> bytes:
    rng = np.random.default_rng(seed)
    base = ndi.gaussian_filter(rng.normal(size=(size, size)), 18)
    base = 0.55 + 0.12 * base / base.std()

    if rough:  # concrete / stone like: multi-scale grain, pits, JPEG artifacts
        for sigma, weight in ((0.8, 0.05), (1.5, 0.05), (3, 0.045), (6, 0.04)):
            layer = ndi.gaussian_filter(rng.normal(size=(size, size)), sigma)
            base = base + weight * layer / layer.std()
        pits = np.zeros((size, size), dtype=np.float32)
        ys = rng.integers(0, size, 90)
        xs = rng.integers(0, size, 90)
        pits[ys, xs] = 1.0
        base = base - 0.35 * np.clip(ndi.gaussian_filter(pits, 1.3) * 12, 0, 1)

    if textured:  # brushed metal: long horizontal streaks
        axes = (30, 0.7) if vertical else (0.7, 30)
        streaks = ndi.gaussian_filter(rng.normal(size=(size, size)), axes)
        base = base + texture_amp * streaks / streaks.std()
    base = base + rng.normal(scale=0.01, size=base.shape)

    if crack:
        canvas = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(canvas)

        def walk(x, y, angle, steps, depth=0):
            for _ in range(steps):
                angle += rng.normal(scale=0.35)
                nx = x + 5 * np.cos(angle)
                ny = y + 5 * np.sin(angle)
                draw.line([(x, y), (nx, ny)], fill=255, width=2)
                x, y = nx, ny
                if depth < 2 and rng.random() < 0.06:
                    walk(x, y, angle + rng.choice([-0.8, 0.8]), steps // 2, depth + 1)

        walk(
            rng.uniform(0.2, 0.4) * size,
            rng.uniform(0.2, 0.8) * size,
            rng.uniform(-0.6, 0.6),
            int(rng.integers(45, 70)),
        )
        line = ndi.gaussian_filter(np.asarray(canvas, dtype=np.float32) / 255.0, 0.8)
        base = base - crack_depth * line

    arr = np.clip(base, 0, 1)
    buffer = io.BytesIO()
    picture = Image.fromarray((arr * 255).astype(np.uint8))
    if rough:
        picture.save(buffer, format="JPEG", quality=35)
    else:
        picture.save(buffer, format="PNG")
    return buffer.getvalue()


DEMOS = {
    "Smooth surface with crack": dict(seed=3, textured=False, crack=True),
    "Brushed surface with crack": dict(seed=4, textured=True, crack=True),
    "Smooth surface, no crack": dict(seed=5, textured=False, crack=False),
    "Brushed surface, no crack": dict(seed=6, textured=True, crack=False),
}

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
STYLE = """
<style>
    .hero {background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
           color: white; padding: 2.2rem; border-radius: 18px;}
    .hero h1 {color: white; margin: 0 0 .5rem 0; font-size: 2.4rem;}
    .hero p {color: #cbd5e1; font-size: 1.15rem; margin: 0;}
    .badge {display: inline-block; background: #2563eb; color: white;
            padding: .25rem .75rem; border-radius: 999px; font-size: .8rem;
            font-weight: 700;}
    .card {background: white; border: 1px solid #e2e8f0; border-radius: 14px;
           padding: 1.1rem;}
    .metric {font-size: 1.5rem; font-weight: 800; color: #0f172a;}
    .small {color: #64748b; font-size: .9rem;}
    .verdict {padding: .9rem 1.2rem; border-radius: 12px; font-weight: 800;
              font-size: 1.3rem; margin-bottom: .6rem;}
    .v-PASS {background: #dcfce7; color: #166534;}
    .v-REVIEW {background: #fef3c7; color: #92400e;}
    .v-DEFECT {background: #fee2e2; color: #991b1b;}
</style>
"""

VERDICT_TEXT = {
    "PASS": "PASS - no crack-like regions found",
    "REVIEW": "REVIEW - candidates were found but rejected by shape filters; check manually",
    "DEFECT": "DEFECT - crack-like regions found",
}


# Widget defaults (keys are Streamlit widget keys). Presets override these.
DEFAULTS: dict = {
    "max_side": 1000,
    "line_type": "dark",
    "blur": 1.5,
    "bg_sigma": 12.0,
    "ridge_z": 4.0,
    "suppress_texture": True,
    "min_noise": 20,
    "max_share": 6.0,
    "window": 96,
    "step": 48,
    "fd_threshold": 1.15,
    "min_pixels": 60,
    "min_length": 20,
    "min_elong": 2.5,
    "max_thick": 12.0,
    "min_contrast": 0.08,
}
CROP_DEFAULTS = {"crop_l": 0, "crop_t": 0, "crop_r": 0, "crop_b": 0}

# Starting points only. They are NOT validated on real parts: calibrate each
# material with the Batch evaluation tab before relying on any of them.
PRESETS: dict[str, dict] = {
    "General (default)": {},
    "Glass: dark cracks on light / backlit": {
        "line_type": "dark", "blur": 1.0, "suppress_texture": False,
        "max_share": 15.0, "max_thick": 25.0, "min_elong": 1.5,
    },
    "Glass: bright cracks on dark background": {
        "line_type": "bright", "blur": 1.0, "suppress_texture": False,
        "max_share": 10.0, "max_thick": 25.0, "min_elong": 1.5,
    },
    "Ceramic / glazed tile": {
        "line_type": "dark", "blur": 1.0, "ridge_z": 3.5,
        "suppress_texture": False, "min_contrast": 0.06,
    },
    "Brushed / machined surface": {
        "line_type": "dark", "blur": 1.5, "ridge_z": 4.5,
        "suppress_texture": True,
    },
}


def build_params(v: dict) -> Params:
    """Map widget values to Params (kept separate from Streamlit for testing)."""
    return Params(
        max_side=int(v["max_side"]), blur=float(v["blur"]),
        line_type=v["line_type"], bg_sigma=float(v["bg_sigma"]),
        ridge_z=float(v["ridge_z"]), suppress_texture=bool(v["suppress_texture"]),
        min_noise_pixels=int(v["min_noise"]),
        max_line_fraction=float(v["max_share"]) / 100.0,
        window=int(v["window"]), step=int(v["step"]),
        fd_threshold=float(v["fd_threshold"]),
        min_region_pixels=int(v["min_pixels"]), min_length=float(v["min_length"]),
        min_elongation=float(v["min_elong"]), max_thickness=float(v["max_thick"]),
        min_contrast=float(v["min_contrast"]),
        crop_left=v.get("crop_l", 0) / 100.0, crop_top=v.get("crop_t", 0) / 100.0,
        crop_right=v.get("crop_r", 0) / 100.0, crop_bottom=v.get("crop_b", 0) / 100.0,
    )


def apply_preset() -> None:
    st.session_state.update({**DEFAULTS, **PRESETS[st.session_state["preset"]]})


def sidebar_params() -> Params:
    for key, value in {**DEFAULTS, **CROP_DEFAULTS}.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.header("Preset")
        st.selectbox(
            "Material / setup", list(PRESETS), key="preset", on_change=apply_preset,
            help="Starting points for common setups. They are not validated on "
                 "real parts; adjust them and check with the Batch evaluation tab.",
        )

        st.header("Image")
        st.select_slider(
            "Max image side (px)", options=[600, 800, 1000, 1200, 1400],
            key="max_side",
            help="Photos are downscaled to this size so pixel-based settings "
                 "behave the same for different cameras.",
        )
        with st.expander("Analysed area (crop)"):
            st.caption(
                "Cut away the part outline, background, labels or reflections at "
                "the border. Percent of the image removed from each side."
            )
            c1, c2 = st.columns(2)
            c1.slider("Left %", 0, 40, key="crop_l")
            c2.slider("Right %", 0, 40, key="crop_r")
            c1.slider("Top %", 0, 40, key="crop_t")
            c2.slider("Bottom %", 0, 40, key="crop_b")

        st.header("Line detection")
        st.radio(
            "Crack appearance", ["dark", "bright", "both"], horizontal=True,
            key="line_type",
            help="Dark: crack darker than the surface. Bright: lighter lines.",
        )
        st.slider("Noise reduction (sigma)", 0.0, 4.0, step=0.1, key="blur")
        st.slider(
            "Background scale", 5.0, 40.0, step=1.0, key="bg_sigma",
            help="Lines thinner than this are compared with their local background.",
        )
        st.slider(
            "Line strength threshold", 2.0, 10.0, step=0.5, key="ridge_z",
            help="In robust standard deviations of the surface. "
                 "Higher selects only stronger lines.",
        )
        st.checkbox(
            "Suppress oriented texture (brushing)", key="suppress_texture",
            help="Removes long parallel streaks. Switch off for glass and glazed "
                 "ceramics, where long straight cracks could be removed too.",
        )
        st.slider("Remove components smaller than", 5, 100, step=5, key="min_noise")
        st.slider(
            "Busy-surface guard (max line share, %)", 1.0, 15.0, step=0.5,
            key="max_share",
            help="If more than this share of the image looks like lines AND they "
                 "are spread over most of it, the surface is treated as textured: "
                 "thresholds are raised and the verdict is capped at REVIEW.",
        )

        st.header("Fractal analysis")
        st.selectbox("Analysis window", [64, 96, 128], key="window")
        st.selectbox("Window step", [32, 48, 64], key="step")
        st.slider("FD alert threshold", 1.00, 1.95, step=0.01, key="fd_threshold")

        st.header("Crack-like filters")
        st.slider("Minimum region pixels", 10, 500, step=10, key="min_pixels")
        st.slider("Minimum crack length (px)", 10, 300, step=5, key="min_length")
        st.slider(
            "Minimum elongation", 1.0, 8.0, step=0.1, key="min_elong",
            help="Ratio of principal axes (orientation independent).",
        )
        st.slider(
            "Maximum line width (px)", 2.0, 60.0, step=1.0, key="max_thick",
            help="Typical local width of the region. Rejects broad dark areas and "
                 "shadows; long thin cracks pass at any length and orientation.",
        )
        st.slider("Minimum contrast", 0.0, 0.5, step=0.01, key="min_contrast")

    return build_params(dict(st.session_state))


def params_frame(p: Params) -> pd.DataFrame:
    return pd.DataFrame([asdict(p)])


def single_image_tab(p: Params) -> None:
    demo = st.selectbox("Or try a synthetic demo image", ["-"] + list(DEMOS))
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])

    if uploaded:
        data, name = uploaded.getvalue(), uploaded.name
    elif demo != "-":
        data, name = make_synthetic(**DEMOS[demo]), demo
    else:
        st.info(
            "Upload a sharp, evenly lit image. Include both normal surface areas "
            "and a visible defect for a useful test."
        )
        return

    try:
        image = prepare_image(data, p)
        with st.spinner("Analysing..."):
            result = analyze_cached(data, asdict(p))
    except Exception as exc:  # corrupt or unsupported file
        st.error(f"Could not process this image: {exc}")
        return

    if p.crop_left or p.crop_top or p.crop_right or p.crop_bottom:
        with st.expander("Analysed area (crop preview)"):
            full = load_image(data, p.max_side)
            box = crop_box(full.width, full.height, p)
            preview = full.copy()
            ImageDraw.Draw(preview).rectangle(box, outline=(37, 99, 235), width=3)
            st.image(preview, width=360)
            st.caption(
                "Only the area inside the blue rectangle is analysed. "
                "Region coordinates below are relative to that area."
            )

    regions = result["regions"]
    flagged_n = sum(r["Decision"] == "Suspicious crack-like region" for r in regions)

    left, right = st.columns([1.15, 0.85])
    with left:
        st.subheader("Analysis result")
        opt1, opt2 = st.columns(2)
        show_rej = opt1.checkbox("Show rejected regions (orange)", True)
        show_heat = opt2.checkbox("Show FD heat map (blue)", False)
        st.image(create_overlay(image, result, show_rej, show_heat), width="stretch")
        st.caption(
            "Red: regions flagged as crack-like. Orange: candidates rejected by "
            "the shape filters. Exploratory analysis, not a confirmed defect diagnosis."
        )

    with right:
        verdict = result["verdict"]
        st.markdown(
            f'<div class="verdict v-{verdict}">{VERDICT_TEXT[verdict]}</div>',
            unsafe_allow_html=True,
        )
        if result["busy"]:
            st.warning(
                "Busy surface: an unusually large part of the image looks like "
                "lines (grain, texture, dirt or edges). Thresholds were raised "
                "automatically and the verdict is capped at REVIEW. Use a closer, "
                "evenly lit photo of a plain area, or tune the filters."
            )
        st.subheader("Image statistics")
        m1, m2 = st.columns(2)
        m1.metric("Image size", f"{image.width} x {image.height}")
        m2.metric("Max local FD", f"{result['fd_map'].max():.2f}")
        m3, m4 = st.columns(2)
        total = image.width * image.height
        m3.metric("Line pixels (share of image)", f"{result['raw_pixels'] / total:.1%}")
        m4.metric("Effective line threshold", f"{result['effective_threshold']:.1f}")
        m5, m6 = st.columns(2)
        m5.metric("Flagged regions", flagged_n)
        m6.metric("Filtered regions", len(regions) - flagged_n)

        st.markdown("**Box-counting formula**")
        st.latex(r"D_B=\lim_{\epsilon\to0}\frac{\ln N(\epsilon)}{\ln(1/\epsilon)}")
        st.caption(
            "N(e): occupied boxes, e: box size. D is the slope of ln N against "
            "ln(1/e) over several box sizes inside each local window."
        )

    st.divider()
    st.subheader("Region decisions")
    if not regions:
        st.success(
            "No region passed the current thresholds. If a visible crack is missed, "
            "lower the line-strength or FD threshold cautiously."
        )
        return

    df = pd.DataFrame(regions)
    st.dataframe(df, width="stretch", hide_index=True)

    export = df.copy()
    for key, value in asdict(p).items():
        export[f"param_{key}"] = value
    export.insert(0, "file", name)
    export.insert(1, "verdict", result["verdict"])
    st.download_button(
        "Download region report with parameters (CSV)",
        export.to_csv(index=False),
        "fractal_vision_regions.csv",
        "text/csv",
    )

    st.divider()
    st.subheader("Check regions against an inspector")
    st.write(
        "Tick the regions that are real cracks. Precision and recall are then "
        "computed for this one image. For a proper estimate use the batch tab."
    )
    review = pd.DataFrame(
        {
            "Region": df["Region"],
            "Decision": df["Decision"],
            "Real crack": False,
        }
    )
    edited = st.data_editor(
        review,
        hide_index=True,
        disabled=["Region", "Decision"],
        key=f"review_{name}",
        width="stretch",
    )
    missed = st.number_input(
        "Real cracks the tool did not mark at all", 0, 1000, 0,
        help="Counted as false negatives together with real cracks that were "
             "rejected by filters.",
    )
    is_flag = edited["Decision"] == "Suspicious crack-like region"
    tp = int((is_flag & edited["Real crack"]).sum())
    fp = int((is_flag & ~edited["Real crack"]).sum())
    fn = int((~is_flag & edited["Real crack"]).sum()) + int(missed)
    metrics = binary_metrics(tp, fp, fn, 0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TP / FP / FN", f"{tp} / {fp} / {fn}")
    c2.metric("Precision", fmt_pct(metrics["Precision"]))
    c3.metric("Recall", fmt_pct(metrics["Recall"]))
    c4.metric("F1 score", "n/a" if metrics["F1"] is None else f"{metrics['F1']:.2f}")
    st.warning(
        "A high FD value alone does not prove a crack. Validate each material and "
        "lighting setup with inspector-confirmed labels before production use."
    )


def batch_tab(p: Params) -> None:
    st.write(
        "Evaluate the current settings on a set of part photos, the way a "
        "production check works: each photo is one part, labelled *has crack* or "
        "*good*. Tune settings on the **calibration** photos only, and report "
        "results from the **test** photos."
    )
    files = st.file_uploader(
        "Upload part photos",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="batch_files",
    )
    if not files:
        return

    table = pd.DataFrame(
        {
            "File": [f.name for f in files],
            "Has crack": False,
            "Set": "test",
        }
    )
    edited = st.data_editor(
        table,
        hide_index=True,
        disabled=["File"],
        column_config={
            "Has crack": st.column_config.CheckboxColumn(
                "Has crack", help="Ground truth confirmed by an inspector"
            ),
            "Set": st.column_config.SelectboxColumn(
                "Set", options=["calibration", "test"], required=True
            ),
        },
        key="batch_editor_" + "|".join(f.name for f in files),
        width="stretch",
    )
    review_as_defect = st.radio(
        "Count REVIEW verdicts as",
        ["pass", "defect"],
        horizontal=True,
        help="'defect' is the cautious choice: uncertain parts go to a person.",
    )

    rows = []
    progress = st.progress(0.0, text="Analysing...")
    for i, f in enumerate(files):
        try:
            res = analyze_cached(f.getvalue(), asdict(p))
            verdict = res["verdict"]
            flagged = sum(r["Decision"] == "Suspicious crack-like region"
                          for r in res["regions"])
        except Exception as exc:
            verdict, flagged = f"ERROR: {exc}", 0
        rows.append({"Verdict": verdict, "Flagged regions": flagged})
        progress.progress((i + 1) / len(files), text=f"Analysing {f.name}")
    progress.empty()

    out = pd.concat([edited.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    ok = ~out["Verdict"].str.startswith("ERROR")
    positive_verdicts = {"DEFECT"} | ({"REVIEW"} if review_as_defect == "defect" else set())
    out["Predicted defect"] = out["Verdict"].isin(positive_verdicts)
    st.dataframe(out, hide_index=True, width="stretch")

    summary = []
    for subset in ["calibration", "test"]:
        sel = out[ok & (out["Set"] == subset)]
        tp = int((sel["Predicted defect"] & sel["Has crack"]).sum())
        fp = int((sel["Predicted defect"] & ~sel["Has crack"]).sum())
        fn = int((~sel["Predicted defect"] & sel["Has crack"]).sum())
        tn = int((~sel["Predicted defect"] & ~sel["Has crack"]).sum())
        m = binary_metrics(tp, fp, fn, tn)
        summary.append(
            {
                "Set": subset,
                "Parts": len(sel),
                "With crack": int(sel["Has crack"].sum()),
                "Good": int((~sel["Has crack"]).sum()),
                "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "Recall (found cracks)": fmt_pct(m["Recall"]),
                "False alarms (good flagged)": fmt_pct(m["False-positive rate"]),
                "Precision": fmt_pct(m["Precision"]),
            }
        )
    st.subheader("Results")
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    st.caption(
        "Targets from the project plan: recall >= 90%, false alarms <= 10%. "
        "Small samples give very uncertain percentages; the protocol asks for at "
        "least 50 cracked and 100 good parts per material."
    )

    export = out.copy()
    for key, value in asdict(p).items():
        export[f"param_{key}"] = value
    st.download_button(
        "Download batch report with parameters (CSV)",
        export.to_csv(index=False),
        "fractal_vision_batch.csv",
        "text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Fractal Vision - Crack Inspection Assistant",
        page_icon="🔍",
        layout="wide",
    )
    st.markdown(STYLE, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
            <span class="badge">EXPLAINABLE COMPUTER VISION</span>
            <h1>Fractal Vision</h1>
            <p>Affordable crack-inspection assistant for small and medium manufacturers.</p>
            <p style="margin-top:.7rem">
                Upload a product photo to explore a local fractal-dimension analysis.
                This is a demonstration prototype, not a validated production
                inspection system.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3 = st.columns(3)
    cards = [
        ("No training dataset", "Start with threshold-based, explainable image analysis."),
        ("Standard camera", "Designed for webcam, smartphone, or basic industrial camera images."),
        ("Inspection report", "Export regions, verdicts and the analysis parameters as CSV."),
    ]
    for col, (title, text) in zip((c1, c2, c3), cards):
        col.markdown(
            f'<div class="card"><div class="metric">{title}</div>'
            f'<div class="small">{text}</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    params = sidebar_params()

    tab_single, tab_batch = st.tabs(["Single image", "Batch evaluation"])
    with tab_single:
        st.header("Try the analysis demo")
        st.write(
            "Upload a clear, well-lit photo of a product surface. The app detects "
            "thin lines, calculates a local box-counting fractal-dimension map, "
            "applies crack-like shape filters and gives a PASS / REVIEW / DEFECT verdict."
        )
        single_image_tab(params)
    with tab_batch:
        st.header("Evaluate on labelled part photos")
        batch_tab(params)

    st.caption(
        "Fractal Vision is an early-stage concept. This demo performs exploratory "
        "image analysis and does not provide a certified quality-control decision."
    )


if __name__ == "__main__":
    main()

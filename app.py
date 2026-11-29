
import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter

st.set_page_config(
    page_title="Fractal Vision — Crack Inspection Assistant",
    page_icon="🔍",
    layout="wide",
)

st.markdown("""
<style>
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: white;
        padding: 2.2rem;
        border-radius: 18px;
    }
    .hero h1 {
        color: white;
        margin: 0 0 .5rem 0;
        font-size: 2.4rem;
    }
    .hero p {
        color: #cbd5e1;
        font-size: 1.15rem;
        margin: 0;
    }
    .badge {
        display: inline-block;
        background: #2563eb;
        color: white;
        padding: .25rem .75rem;
        border-radius: 999px;
        font-size: .8rem;
        font-weight: 700;
    }
    .card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.1rem;
    }
    .metric {
        font-size: 1.5rem;
        font-weight: 800;
        color: #0f172a;
    }
    .small {
        color: #64748b;
        font-size: .9rem;
    }
</style>
""", unsafe_allow_html=True)


def to_gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def preprocess(gray: np.ndarray, blur: int, contrast: float) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(gray * 255, 0, 255)))

    if blur > 0:
        image = image.filter(ImageFilter.GaussianBlur(blur))

    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = arr.mean()
    return np.clip((arr - mean) * contrast + mean, 0, 1)


def edge_strength(gray: np.ndarray) -> np.ndarray:
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return np.sqrt(gx ** 2 + gy ** 2)


def threshold_mask(edge: np.ndarray, limit: float, invert: bool = False) -> np.ndarray:
    """
    Detect strong edges by default.
    - Normal mode: edge strength > threshold
    - Inverted mode: edge strength < threshold
    """
    if invert:
        mask = edge < limit
    else:
        mask = edge > limit

    return mask.astype(np.uint8)


def remove_small_components(mask: np.ndarray, min_pixels: int = 20) -> np.ndarray:
    height, width = mask.shape
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    visited = np.zeros_like(mask, dtype=bool)

    for y in range(height):
        for x in range(width):
            if mask[y, x] and not visited[y, x]:
                stack = [(y, x)]
                visited[y, x] = True
                pixels = []

                while stack:
                    cy, cx = stack.pop()
                    pixels.append((cy, cx))

                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and mask[ny, nx]
                            and not visited[ny, nx]
                        ):
                            visited[ny, nx] = True
                            stack.append((ny, nx))

                if len(pixels) >= min_pixels:
                    for py, px in pixels:
                        cleaned[py, px] = 1

    return cleaned


def box_counting_dimension(
    mask: np.ndarray,
    scales: tuple[int, ...] = (2, 4, 8, 16, 32),
) -> float:
    ys, xs = np.where(mask > 0)

    if len(ys) < 10:
        return 0.0

    log_inverse_sizes = []
    log_box_counts = []

    for scale in scales:
        boxes = set(zip(ys // scale, xs // scale))
        log_inverse_sizes.append(np.log(1.0 / scale))
        log_box_counts.append(np.log(len(boxes)))

    slope, _ = np.polyfit(log_inverse_sizes, log_box_counts, 1)
    return float(slope)


def local_fractal_map(
    mask: np.ndarray,
    window: int = 96,
    step: int = 48,
) -> np.ndarray:
    height, width = mask.shape
    fd_map = np.zeros((height, width), dtype=np.float32)

    for y in range(0, max(height - window, 1) + 1, step):
        for x in range(0, max(width - window, 1) + 1, step):
            patch = mask[y:y + window, x:x + window]
            fd = box_counting_dimension(patch)
            fd_map[y:y + window, x:x + window] = np.maximum(
                fd_map[y:y + window, x:x + window],
                fd,
            )

    return fd_map


def analyze_regions(
    mask: np.ndarray,
    fd_map: np.ndarray,
    gray: np.ndarray,
    fd_threshold: float,
    min_pixels: int,
    min_elongation: float,
    max_width: int,
    min_contrast: float,
) -> list[dict]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    suspicious = (mask > 0) & (fd_map >= fd_threshold)
    regions = []

    for y in range(height):
        for x in range(width):
            if suspicious[y, x] and not visited[y, x]:
                stack = [(y, x)]
                visited[y, x] = True
                pixels = []

                while stack:
                    cy, cx = stack.pop()
                    pixels.append((cy, cx))

                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and suspicious[ny, nx]
                            and not visited[ny, nx]
                        ):
                            visited[ny, nx] = True
                            stack.append((ny, nx))

                if len(pixels) < min_pixels:
                    continue

                ys = np.array([p[0] for p in pixels])
                xs = np.array([p[1] for p in pixels])

                region_height = ys.max() - ys.min() + 1
                region_width = xs.max() - xs.min() + 1
                elongation = max(region_height, region_width) / max(
                    min(region_height, region_width), 1
                )

                y_start = max(ys.min() - 5, 0)
                y_end = min(ys.max() + 6, height)
                x_start = max(xs.min() - 5, 0)
                x_end = min(xs.max() + 6, width)

                surrounding = gray[y_start:y_end, x_start:x_end]
                contrast = (
                    float(surrounding.max() - surrounding.min())
                    if surrounding.size
                    else 0.0
                )

                region_fd = float(fd_map[ys, xs].max())
                passes_filters = (
                    elongation >= min_elongation
                    and region_width <= max_width
                    and contrast >= min_contrast
                )

                regions.append(
                    {
                        "Region": len(regions) + 1,
                        "X": int(xs.min()),
                        "Y": int(ys.min()),
                        "Width": int(region_width),
                        "Height": int(region_height),
                        "Pixels": int(len(pixels)),
                        "Max FD": round(region_fd, 3),
                        "Elongation": round(float(elongation), 2),
                        "Contrast": round(contrast, 3),
                        "Decision": (
                            "Suspicious crack-like region"
                            if passes_filters
                            else "Rejected by filters"
                        ),
                    }
                )

    return regions


def create_overlay(
    image: Image.Image,
    fd_map: np.ndarray,
    fd_threshold: float,
) -> Image.Image:
    base = image.convert("RGB").copy()
    overlay_array = np.zeros((base.height, base.width, 4), dtype=np.uint8)

    high = fd_map >= fd_threshold
    medium = (fd_map >= fd_threshold * 0.85) & ~high

    overlay_array[high] = [239, 68, 68, 150]
    overlay_array[medium] = [245, 158, 11, 120]

    overlay_image = Image.fromarray(overlay_array, "RGBA")
    return Image.alpha_composite(
        base.convert("RGBA"),
        overlay_image,
    ).convert("RGB")


st.markdown("""
<div class="hero">
    <span class="badge">EXPLAINABLE COMPUTER VISION</span>
    <h1>Fractal Vision</h1>
    <p>
        Affordable crack-inspection assistant for small and medium manufacturers.
    </p>
    <p style="margin-top:.7rem">
        Upload a product photo to explore a local fractal-dimension analysis.
        This is a demonstration prototype, not a validated production inspection system.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="card">
        <div class="metric">No training dataset</div>
        <div class="small">
            Start with threshold-based, explainable image analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="card">
        <div class="metric">Standard camera</div>
        <div class="small">
            Designed for webcam, smartphone, or basic industrial camera images.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="card">
        <div class="metric">Inspection report</div>
        <div class="small">
            Export suspicious regions and analysis parameters as CSV.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()
st.header("Try the analysis demo")
st.write(
    "Upload a clear, well-lit photo of a product surface. "
    "The app calculates a local box-counting fractal-dimension map, "
    "applies crack-like shape filters, and highlights suspicious regions."
)

with st.sidebar:
    st.header("Segmentation")

    edge_threshold = st.slider(
        "Edge threshold",
        0.05,
        0.80,
        0.20,
        0.01,
        help="Higher values select fewer, stronger edges.",
    )

    blur = st.slider(
        "Noise reduction",
        0,
        5,
        2,
        help="Gaussian blur radius before edge analysis.",
    )

    contrast = st.slider(
        "Contrast enhancement",
        0.5,
        3.0,
        1.4,
        0.1,
    )

    invert = st.checkbox(
        "Detect bright lines instead of dark lines",
        False,
    )

    min_noise_pixels = st.slider(
        "Remove components smaller than",
        5,
        100,
        20,
        5,
        help="Removes tiny isolated noise before fractal analysis.",
    )

    st.header("Fractal analysis")

    window = st.selectbox(
        "Analysis window",
        [64, 96, 128],
        index=1,
    )

    step = st.selectbox(
        "Window step",
        [32, 48, 64],
        index=1,
    )

    fd_threshold = st.slider(
        "FD alert threshold",
        1.00,
        1.95,
        1.45,
        0.01,
    )

    st.header("Crack-like filters")

    min_region_pixels = st.slider(
        "Minimum region pixels",
        10,
        500,
        60,
        10,
    )

    min_elongation = st.slider(
        "Minimum elongation",
        1.0,
        8.0,
        2.5,
        0.1,
        help="2.5 means the region must be at least 2.5 times longer than it is wide.",
    )

    max_region_width = st.slider(
        "Maximum region width",
        10,
        400,
        120,
        5,
        help="Rejects broad dark areas, shadows, and large textures.",
    )

    min_contrast = st.slider(
        "Minimum contrast",
        0.0,
        1.0,
        0.20,
        0.01,
    )

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    if max(image.size) > 1400:
        image.thumbnail((1400, 1400), Image.LANCZOS)

    gray = to_gray(image)
    processed = preprocess(gray, blur, contrast)
    edges = edge_strength(processed)

    raw_mask = threshold_mask(edges, edge_threshold, invert)
    mask = remove_small_components(raw_mask, min_noise_pixels)

    fd_map = local_fractal_map(mask, window, step)
    regions = analyze_regions(
        mask=mask,
        fd_map=fd_map,
        gray=gray,
        fd_threshold=fd_threshold,
        min_pixels=min_region_pixels,
        min_elongation=min_elongation,
        max_width=max_region_width,
        min_contrast=min_contrast,
    )

    result_image = create_overlay(image, fd_map, fd_threshold)

    left, right = st.columns([1.15, 0.85])

    with left:
        st.subheader("Analysis result")
        st.image(result_image, width="stretch")
        st.caption(
            "Red: high-FD areas. Orange: lower-priority areas. "
            "This is exploratory analysis, not a confirmed defect diagnosis."
        )

    with right:
        st.subheader("Image statistics")

        metric_1, metric_2 = st.columns(2)

        metric_1.metric(
            "Image size",
            f"{image.width} × {image.height}",
        )

        metric_2.metric(
            "Candidate pixels",
            f"{int(mask.sum()):,}",
        )

        metric_3, metric_4 = st.columns(2)

        metric_3.metric(
            "Raw candidate pixels",
            f"{int(raw_mask.sum()):,}",
        )

        metric_4.metric(
            "Max local FD",
            f"{fd_map.max():.2f}",
        )

        suspicious_count = sum(
            1 for region in regions
            if region["Decision"] == "Suspicious crack-like region"
        )

        rejected_count = len(regions) - suspicious_count

        metric_5, metric_6 = st.columns(2)

        metric_5.metric(
            "Flagged regions",
            suspicious_count,
        )

        metric_6.metric(
            "Filtered regions",
            rejected_count,
        )

        st.markdown("**Box-counting formula**")
        st.latex(
            r"D_B=\frac{\log N(\epsilon)}{\log(1/\epsilon)}"
        )
        st.caption(
            "N(ε): occupied boxes. ε: box size. "
            "FD is estimated from multiple box sizes in each local window."
        )

    st.divider()
    st.subheader("Region decisions")

    if regions:
        region_df = pd.DataFrame(regions)
        st.dataframe(region_df, width="stretch")

        csv_buffer = io.StringIO()
        region_df.to_csv(csv_buffer, index=False)

        st.download_button(
            "Download region report (CSV)",
            csv_buffer.getvalue(),
            "fractal_vision_regions.csv",
            "text/csv",
        )
    else:
        st.success(
            "No region passed the current filters. "
            "Reduce the edge threshold or FD threshold cautiously if needed."
        )

    st.divider()
    st.header("Validate against inspector labels")
    st.write(
        "Enter the number of regions confirmed by an inspector. "
        "Use this to estimate whether the current settings are useful."
    )

    tp, fp, fn, tn = st.columns(4)

    true_positives = tp.number_input(
        "True positives (TP)",
        0,
        10000,
        0,
    )

    false_positives = fp.number_input(
        "False positives (FP)",
        0,
        10000,
        0,
    )

    false_negatives = fn.number_input(
        "False negatives (FN)",
        0,
        10000,
        0,
    )

    true_negatives = tn.number_input(
        "True negatives (TN)",
        0,
        1000000,
        0,
    )

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives > 0
        else 0.0
    )

    false_positive_rate = (
        false_positives / (false_positives + true_negatives)
        if false_positives + true_negatives > 0
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)

    metric_1.metric("Precision", f"{precision:.1%}")
    metric_2.metric("Recall", f"{recall:.1%}")
    metric_3.metric("False-positive rate", f"{false_positive_rate:.1%}")
    metric_4.metric("F1 score", f"{f1_score:.2f}")

    st.latex(
        r"\text{Precision}=\frac{TP}{TP+FP}"
        r"\qquad"
        r"\text{Recall}=\frac{TP}{TP+FN}"
    )

    st.latex(
        r"\text{FPR}=\frac{FP}{FP+TN}"
        r"\qquad"
        r"F1=\frac{2PR}{P+R}"
    )

    st.warning(
        "A high FD value alone does not prove a crack. "
        "Validate each material and lighting setup with inspector-confirmed labels "
        "before production use."
    )
else:
    st.info(
        "Upload a sharp, evenly lit image. "
        "Include both normal surface areas and a visible defect for a useful test."
    )

st.caption(
    "Fractal Vision is an early-stage concept. "
    "This demo performs exploratory image analysis and does not provide "
    "a certified quality-control decision."
)

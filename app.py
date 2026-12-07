import time
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from src.region_growing import region_growing
from src.preprocessing import preprocess_image
from src.postprocessing import refine_mask, extract_boundaries
from src.metrics import region_metrics

st.set_page_config(
    page_title="RegionGrow Pro",
    page_icon="◈",
    layout="wide"
)

st.markdown("""
<style>
.stApp {background:#0b1120;color:#e5e7eb;}
.block-container {max-width:1600px;padding-top:1.5rem;}
[data-testid="stMetric"] {
    background:#151f32;border:1px solid #26364e;
    padding:15px;border-radius:12px;
}
section[data-testid="stSidebar"] {background:#101a2b;}
h1,h2,h3 {color:#e5efff;}
div.stButton>button {
    border-radius:8px;border:1px solid #38577d;
}
</style>
""", unsafe_allow_html=True)

st.title("◈ RegionGrow Pro")
st.caption("INTELLIGENT IMAGE SEGMENTATION WORKBENCH  |  COMPUTER VISION")

uploaded = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded is None:
    st.info("Upload an image to initialize the segmentation workbench.")
    st.markdown("""
    **WORKBENCH MODULES**

    Interactive Region Growing · Multi-seed Segmentation ·
    Colour Space Analysis · Morphological Refinement ·
    Boundary Extraction · Region Analytics
    """)
    st.stop()

image = np.array(Image.open(uploaded).convert("RGB"))

if "region_seeds" not in st.session_state:
    st.session_state.region_seeds = []

with st.sidebar:
    st.header("Segmentation Controls")

    color_space = st.selectbox("Colour Space", ["LAB", "RGB", "HSV"])
    connectivity = st.radio("Connectivity", [4, 8], horizontal=True)
    mode = st.selectbox("Growth Strategy", ["Fixed", "Floating"])
    tolerance = st.slider("Colour Tolerance", 1, 100, 20)

    st.divider()
    st.subheader("Preprocessing")
    denoise = st.checkbox("Bilateral denoising")
    contrast = st.checkbox("CLAHE contrast enhancement")

    st.divider()
    st.subheader("Mask Refinement")
    refine = st.checkbox("Enable morphological refinement")
    morph_method = st.selectbox(
        "Operation", ["Opening", "Closing", "Dilation", "Erosion"]
    )
    kernel_size = st.slider("Kernel size", 1, 15, 3, 2)

    st.divider()
    st.caption(f"Image: {image.shape[1]} × {image.shape[0]} px")

processed = preprocess_image(
    image, denoise=denoise, contrast=contrast
)

left, right = st.columns([1.5, 1])

with left:
    st.subheader("01 · Interactive Seed Selection")
    st.caption("Click the image to add seed points.")

    display_image = Image.fromarray(processed)
    clicked = streamlit_image_coordinates(
        display_image,
        key="region_seed_selector",
        width=750
    )

    if clicked:
        point = (int(clicked["x"]), int(clicked["y"]))
        if point not in st.session_state.region_seeds:
            st.session_state.region_seeds.append(point)

    st.write("Selected seeds:", st.session_state.region_seeds)

    c1, c2 = st.columns(2)
    if c1.button("Clear seeds"):
        st.session_state.region_seeds = []
        st.rerun()

    if c2.button("Undo last seed"):
        if st.session_state.region_seeds:
            st.session_state.region_seeds.pop()
            st.rerun()

    st.caption("Select multiple points to segment multiple similar regions.")

with right:
    st.subheader("02 · Segmentation Results")

    if not st.session_state.region_seeds:
        st.info("Click the image to select at least one seed point.")
        st.stop()

    start = time.perf_counter()

    try:
        result = region_growing(
            processed,
            seeds=st.session_state.region_seeds,
            tolerance=tolerance,
            color_space=color_space,
            connectivity=connectivity,
            mode=mode
        )

        mask = result["mask"]

        if refine:
            mask = refine_mask(mask, morph_method, kernel_size)

        elapsed = (time.perf_counter() - start) * 1000

        segmented = cv2.bitwise_and(
            processed, processed, mask=mask
        )

        overlay = processed.copy()
        overlay[mask > 0] = (
            0.65 * overlay[mask > 0] +
            0.35 * np.array([0, 255, 120])
        ).astype(np.uint8)

        boundary, contours = extract_boundaries(mask)
        boundary_view = processed.copy()
        boundary_view[boundary > 0] = [255, 40, 40]

        stats = region_metrics(mask)

    except Exception as exc:
        st.error(f"Segmentation error: {exc}")
        st.stop()

    st.success("Segmentation completed")

    c1, c2 = st.columns(2)
    c1.metric("Segmented Area", f"{stats['Area (%)']:.2f}%")
    c2.metric("Processing Time", f"{elapsed:.2f} ms")

    c3, c4 = st.columns(2)
    c3.metric("Region Pixels", f"{stats['Area (pixels)']:,}")
    c4.metric("Connected Regions", stats["Connected Regions"])

st.divider()
st.header("03 · Visual Analysis")

tabs = st.tabs([
    "Segmentation Overlay",
    "Binary Mask",
    "Extracted Region",
    "Boundary Detection",
    "Region Analytics",
    "Colour Space Comparison"
])

with tabs[0]:
    st.image(overlay, caption="Segmented region overlay", width="stretch")

with tabs[1]:
    st.image(mask, caption="Binary segmentation mask", clamp=True, width="stretch")

with tabs[2]:
    st.image(segmented, caption="Extracted segmented region", width="stretch")

with tabs[3]:
    st.image(boundary_view, caption="Detected region boundaries", width="stretch")

with tabs[4]:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Area", f"{stats['Area (pixels)']:,} px")
    metric_cols[1].metric("Perimeter", f"{stats['Perimeter (pixels)']:.1f} px")
    metric_cols[2].metric("Compactness", f"{stats['Compactness']:.4f}")
    metric_cols[3].metric("Centroid X", f"{stats['Centroid']['x']:.1f}")

    st.json(stats)

    histogram = px.histogram(
        x=cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY).ravel(),
        nbins=64,
        title="Input Image Intensity Distribution"
    )
    st.plotly_chart(histogram, width="stretch")

with tabs[5]:
    comparisons = []

    for space in ["RGB", "LAB", "HSV"]:
        comparison = region_growing(
            processed,
            st.session_state.region_seeds,
            tolerance,
            space,
            connectivity,
            mode
        )
        comparisons.append({
            "Colour Space": space,
            "Area (pixels)": comparison["area_pixels"],
            "Area (%)": comparison["area_percentage"]
        })

    comparison_df = pd.DataFrame(comparisons)
    st.dataframe(comparison_df, width="stretch", hide_index=True)

    fig = px.bar(
        comparison_df,
        x="Colour Space",
        y="Area (pixels)",
        color="Colour Space",
        title="Segmentation Area by Colour Space"
    )
    st.plotly_chart(fig, width="stretch")

st.divider()
st.header("04 · Export Results")

col1, col2, col3 = st.columns(3)

def png_bytes(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()

col1.download_button(
    "Download Binary Mask",
    png_bytes(mask),
    "region-mask.png",
    "image/png"
)

col2.download_button(
    "Download Segmentation Overlay",
    png_bytes(overlay),
    "region-overlay.png",
    "image/png"
)

col3.download_button(
    "Download Extracted Region",
    png_bytes(segmented),
    "segmented-region.png",
    "image/png"
)

st.download_button(
    "Download Region Analytics CSV",
    pd.DataFrame([stats]).to_csv(index=False),
    "region-analytics.csv",
    "text/csv"
)

st.caption("RegionGrow Pro | Intelligent Image Segmentation Laboratory")

# High-contrast visual refinement
st.markdown("""
<style>
html, body, [class*="stApp"] {
    color: #E8EEF8 !important;
}
h1, h2, h3, h4, h5, h6, p, span, label, li,
.stMarkdown, [data-testid="stWidgetLabel"],
[data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #E8EEF8 !important;
}
[data-testid="stSidebar"] {
    background: #111B2D !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #DCE6F5 !important;
}
[data-testid="stMetric"] {
    background: #172338 !important;
    border: 1px solid #34445D !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
[data-testid="stMetricLabel"] { color: #B9C8DC !important; }
[data-testid="stMetricValue"] { color: #FFFFFF !important; }
[data-testid="stCaptionContainer"] p,
small, .stCaption { color: #AEBED3 !important; }
[data-baseweb="tab"] { color: #C8D4E5 !important; }
[data-baseweb="tab"][aria-selected="true"] {
    color: #FF526B !important;
}
.stPlotlyChart .bg {
    fill: #0B1220 !important;
}
.stPlotlyChart text,
.stPlotlyChart .xtick text,
.stPlotlyChart .ytick text,
.stPlotlyChart .legend text,
.stPlotlyChart .gtitle {
    fill: #E8EEF8 !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid #34445D !important;
    border-radius: 10px !important;
}
[data-testid="stDataFrame"] * {
    color: #E8EEF8 !important;
}
</style>
""", unsafe_allow_html=True)

# Final UI typography and contrast correction
st.markdown("""
<style>
:root { color-scheme: dark; }

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #0B1220 !important;
    color: #E8EEF8 !important;
    font-size: 16px !important;
}

[data-testid="stHeader"] { background: #0B1220 !important; }
[data-testid="stSidebar"] { background: #111B2D !important; }

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #E3ECF8 !important;
    font-size: 14px !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-size: 18px !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] h1 {
    font-size: 36px !important;
    color: #F4F7FC !important;
}
[data-testid="stMain"] h2 {
    font-size: 27px !important;
    color: #F0F4FA !important;
}
[data-testid="stMain"] h3 {
    font-size: 21px !important;
    color: #E8EEF8 !important;
}
[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] span,
[data-testid="stMain"] [data-testid="stWidgetLabel"] {
    color: #DCE6F5 !important;
    font-size: 15px !important;
}
[data-testid="stCaptionContainer"] p {
    color: #AFC0D6 !important;
    font-size: 13px !important;
}

[data-testid="stMetric"] {
    background: #172338 !important;
    border: 1px solid #34445D !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
[data-testid="stMetricLabel"] {
    color: #C2D0E2 !important;
    font-size: 14px !important;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 27px !important;
}

[data-baseweb="select"] *,
[data-baseweb="input"] * {
    color: #182235 !important;
}
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {
    font-size: 14px !important;
    font-weight: 600 !important;
}

[data-baseweb="tab"] {
    color: #C8D4E5 !important;
    font-size: 14px !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #FF657B !important;
}

[data-testid="stJson"],
[data-testid="stJson"] > div,
[data-testid="stJson"] pre,
[data-testid="stJson"] code,
.stCode, .stCode pre, pre, code {
    background: #111B2D !important;
    color: #E8EEF8 !important;
    font-size: 13px !important;
}
[data-testid="stJson"] span { color: #DCE6F5 !important; }

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111B2D !important;
    color: #E8EEF8 !important;
    border: 1px solid #34445D !important;
    border-radius: 10px !important;
}

.stPlotlyChart,
.stPlotlyChart .js-plotly-plot,
.stPlotlyChart .plot-container,
.stPlotlyChart .svg-container {
    background: #0B1220 !important;
}
.stPlotlyChart .bg { fill: #0B1220 !important; }
.stPlotlyChart text,
.stPlotlyChart .xtick text,
.stPlotlyChart .ytick text,
.stPlotlyChart .legend text,
.stPlotlyChart .gtitle {
    fill: #E8EEF8 !important;
    color: #E8EEF8 !important;
}

[data-testid="stImage"] {
    display: flex !important;
    justify-content: center !important;
}
[data-testid="stImage"] img {
    width: auto !important;
    height: auto !important;
    max-width: min(100%, 820px) !important;
    max-height: 620px !important;
    object-fit: contain !important;
    margin: 0 auto !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

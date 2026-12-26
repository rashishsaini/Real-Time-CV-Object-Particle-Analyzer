"""Streamlit interface for the image-based particle analyzer."""

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from analyzer.io import load_image
from analyzer.segment import segment_particles


def _scaled_odd_kernel(kernel_size, scale):
    if kernel_size is None:
        return None
    scaled = max(1, int(round(kernel_size * scale)))
    return scaled if scaled % 2 else max(1, scaled - 1)


@st.cache_data(show_spinner=False)
def _threshold_count_data(image, polarity, denoise_strength, use_clahe,
                          morphology_kernel, open_iterations, close_iterations,
                          crop_fraction, marked_threshold, illumination_correction,
                          illumination_kernel, use_watershed, peak_separation,
                          max_dimension=480):
    """Count particles across thresholds on a cached, scaled-down image."""
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1:
        small_width = max(1, int(round(width * scale)))
        small_height = max(1, int(round(height * scale)))
        small_image = cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA)
    else:
        small_image = image
    small_height, small_width = small_image.shape[:2]
    crop = None
    if crop_fraction > 0:
        crop_height = max(1, min(small_height, int(round(small_height * (1 - crop_fraction)))))
        crop = (0, 0, small_width, crop_height)
    kernel = _scaled_odd_kernel(morphology_kernel, scale)
    scaled_illumination_kernel = _scaled_odd_kernel(illumination_kernel, scale)
    scaled_peak_separation = max(1, int(round(peak_separation * scale)))
    thresholds = sorted(set(range(0, 256, 16)) | {255, int(round(marked_threshold))})
    counts = []
    for value in thresholds:
        labels = segment_particles(
            small_image,
            threshold=value,
            particle_polarity=polarity,
            denoise_strength=denoise_strength,
            use_clahe=use_clahe,
            crop=crop,
            morphology_kernel=kernel,
            open_iterations=open_iterations,
            close_iterations=close_iterations,
            illumination_correction=illumination_correction,
            illumination_kernel=scaled_illumination_kernel,
            use_watershed=use_watershed,
            peak_separation=scaled_peak_separation,
        )
        counts.append(int(labels.max()))
    return thresholds, counts


def _contour_overlay(image, labels):
    overlay = image.copy()
    binary = np.where(labels > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 40, 30), 2)
    return overlay


def main():
    st.title("Image-Based Particle Analyzer")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "tif", "tiff"])

    with st.sidebar:
        st.header("Segmentation settings")
        polarity = st.selectbox("Particle appearance", ["dark", "light"])
        threshold_mode = st.radio("Threshold", ["Otsu", "Manual"])
        threshold = st.slider("Manual threshold", 0, 255, 128, disabled=threshold_mode == "Otsu")
        denoise_strength = st.slider("Denoise strength", 0, 20, 0)
        use_clahe = st.checkbox("Apply CLAHE")
        illumination_correction = st.checkbox("Correct uneven illumination")
        illumination_kernel = st.slider(
            "Illumination background kernel", 3, 501, 101, step=2,
            disabled=not illumination_correction,
            help="Choose an odd kernel size larger than the biggest particle.",
        )
        morphology_kernel = st.select_slider("Cleanup kernel size", options=[1, 3, 5, 7, 9, 11, 13, 15], value=3)
        open_iterations = st.slider("Opening iterations", 0, 3, 1)
        close_iterations = st.slider("Closing iterations", 0, 3, 1)
        use_watershed = st.checkbox("Split touching particles (watershed)")
        peak_separation = st.slider(
            "Watershed peak separation (pixels)", 1, 100, 10,
            disabled=not use_watershed,
            help="Minimum spacing used to identify separate distance-transform peaks.",
        )
        exclude_bottom = st.checkbox("Exclude bottom strip (scale bar)")
        excluded_percent = st.slider("Bottom strip to exclude (%)", 1, 40, 10, disabled=not exclude_bottom)

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    image = load_image(uploaded.getvalue())
    crop_fraction = excluded_percent / 100 if exclude_bottom else 0.0
    crop = None
    if crop_fraction:
        crop = (0, 0, image.shape[1], max(1, int(round(image.shape[0] * (1 - crop_fraction)))))
    chosen_threshold = threshold if threshold_mode == "Manual" else None
    labels, intermediates = segment_particles(
        image,
        threshold=chosen_threshold,
        particle_polarity=polarity,
        denoise_strength=denoise_strength,
        use_clahe=use_clahe,
        crop=crop,
        morphology_kernel=morphology_kernel,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        return_intermediates=True,
        illumination_correction=illumination_correction,
        illumination_kernel=illumination_kernel,
        use_watershed=use_watershed,
        peak_separation=peak_separation,
    )
    particle_count = int(labels.max())
    current_threshold = intermediates["threshold_value"]

    st.subheader(f"Detected particles: {particle_count}")
    original_col, overlay_col = st.columns(2)
    original_col.image(image, caption="Original", use_container_width=True)
    overlay_col.image(_contour_overlay(image, labels), caption="Particle contours", use_container_width=True)

    st.subheader("Processing pipeline")
    stage_names = [
        ("Grayscale", "Grayscale"),
        ("Denoised", "Denoised"),
        ("Illumination corrected", "Illumination corrected" if illumination_correction else "Illumination correction off"),
        ("Contrast enhanced", "Contrast enhanced"),
        ("Threshold mask", "Threshold mask"),
        ("Cleaned mask", "Cleaned mask"),
    ]
    stage_columns = st.columns(len(stage_names))
    for column, (name, caption) in zip(stage_columns, stage_names):
        column.image(intermediates[name], caption=caption, use_container_width=True, clamp=True)

    st.subheader("Particle count vs threshold")
    thresholds, counts = _threshold_count_data(
        image,
        polarity,
        denoise_strength,
        use_clahe,
        morphology_kernel,
        open_iterations,
        close_iterations,
        crop_fraction,
        current_threshold,
        illumination_correction,
        illumination_kernel,
        use_watershed,
        peak_separation,
    )
    marked_count = counts[thresholds.index(int(round(current_threshold)))]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=thresholds, y=counts, mode="lines+markers", name="Count"))
    figure.add_trace(go.Scatter(
        x=[current_threshold], y=[marked_count], mode="markers", name="Current threshold",
        marker={"size": 12, "color": "red", "symbol": "diamond"},
    ))
    figure.add_vline(x=current_threshold, line_dash="dash", line_color="red")
    figure.update_layout(xaxis_title="Threshold", yaxis_title="Particle count", height=380)
    st.plotly_chart(figure, use_container_width=True)


if __name__ == "__main__":
    main()

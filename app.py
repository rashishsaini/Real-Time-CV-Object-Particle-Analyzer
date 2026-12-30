"""Streamlit interface for the image-based particle analyzer."""

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from analyzer.io import load_image
from analyzer.calibration import calibrate_scale
from analyzer.measure import measure_particles
from analyzer.segment import segment_particles
from analyzer.stats import size_distribution, summarize_sizes
from analyzer.yolo_segment import masks_to_label_mask, predict_yolo_masks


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
                          min_area_px, exclude_border,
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
    scaled_min_area = min_area_px * scale * scale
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
        counts.append(len(measure_particles(
            labels, min_area_px=scaled_min_area, exclude_border=exclude_border
        )))
    return thresholds, counts


def _contour_overlay(image, labels, measurements):
    overlay = image.copy()
    font_scale = max(0.4, min(image.shape[:2]) / 700.0)
    for number, particle_id in enumerate(measurements["particle_id"], start=1):
        binary = (labels == int(particle_id)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cv2.drawContours(overlay, contours, -1, (255, 50, 30), 2)
        moments = cv2.moments(binary, binaryImage=True)
        if moments["m00"]:
            center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
            text = str(number)
            cv2.putText(overlay, text, center, cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, text, center, cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 0), 1, cv2.LINE_AA)
    return overlay


@st.cache_data(show_spinner="Running YOLO segmentation...")
def _cached_yolo_masks(image, weights_path, iou, image_size, max_det):
    """Cache detections made with a low score floor for confidence plotting."""
    return predict_yolo_masks(
        image,
        weights_path=weights_path,
        confidence=0.001,
        iou=iou,
        image_size=image_size,
        max_det=max_det,
    )


def main():
    st.title("Image-Based Particle Analyzer")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "tif", "tiff"])

    with st.sidebar:
        st.header("Segmentation settings")
        method = st.selectbox("Segmentation method", ["OpenCV + watershed", "YOLOv8-seg"])
        if method == "YOLOv8-seg":
            yolo_confidence = st.slider("Confidence", 0.01, 1.0, 0.25, step=0.01)
            yolo_iou = st.slider("IoU", 0.0, 1.0, 0.7, step=0.01)
            yolo_image_size = st.select_slider("Image size", options=[320, 416, 512, 640, 768, 960, 1280, 1536], value=640)
            yolo_max_det = st.number_input("Maximum detections", min_value=1, max_value=10000, value=1000, step=100)
            yolo_weights = st.text_input("Weights path", value="yolov8n-seg.pt")
        else:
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
        st.divider()
        min_area_px = st.number_input("Minimum particle area (pixels²)", min_value=0, value=0, step=1)
        exclude_border = st.checkbox("Exclude particles touching image border")
        use_calibration = st.checkbox("Apply scale-bar calibration")
        pixel_to_micron = None
        if use_calibration:
            scale_bar_pixels = st.number_input("Scale bar length (pixels)", min_value=1, value=100, step=1)
            scale_bar_microns = st.number_input("Scale bar length (microns)", min_value=0.001, value=10.0, step=1.0)
            pixel_to_micron = calibrate_scale(scale_bar_pixels, scale_bar_microns)

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    image = load_image(uploaded.getvalue())
    crop_fraction = 0.0
    if method == "YOLOv8-seg":
        try:
            masks, confidences = _cached_yolo_masks(
                image, yolo_weights, yolo_iou, yolo_image_size, int(yolo_max_det)
            )
            labels = masks_to_label_mask(masks, confidences, image.shape, yolo_confidence)
        except Exception as exc:
            st.error(f"YOLO segmentation failed: {exc}")
            return
        yolo_union = np.where(labels > 0, 255, 0).astype(np.uint8)
        label_visual = cv2.applyColorMap((labels % 256).astype(np.uint8), cv2.COLORMAP_TURBO)
        label_visual = cv2.cvtColor(label_visual, cv2.COLOR_BGR2RGB)
        label_visual[labels == 0] = 0
        pipeline_images = [("YOLO mask", yolo_union), ("Instance labels", label_visual)]
    else:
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
        pipeline_images = [
            ("Grayscale", intermediates["Grayscale"]),
            ("Denoised", intermediates["Denoised"]),
            ("Illumination corrected" if illumination_correction else "Illumination correction off", intermediates["Illumination corrected"]),
            ("Contrast enhanced", intermediates["Contrast enhanced"]),
            ("Threshold mask", intermediates["Threshold mask"]),
            ("Cleaned mask", intermediates["Cleaned mask"]),
        ]
        current_threshold = intermediates["threshold_value"]
    measurements = measure_particles(
        labels,
        pixel_to_micron=pixel_to_micron,
        min_area_px=min_area_px,
        exclude_border=exclude_border,
    )
    particle_count = len(measurements)

    st.subheader(f"Detected particles: {particle_count}")
    original_col, overlay_col = st.columns(2)
    original_col.image(image, caption="Original", use_container_width=True)
    overlay_col.image(_contour_overlay(image, labels, measurements), caption="Numbered particle contours", use_container_width=True)

    st.subheader("Particle measurements")
    st.dataframe(measurements, use_container_width=True, hide_index=True)
    st.download_button(
        "Download measurements as CSV",
        data=measurements.to_csv(index=False).encode("utf-8"),
        file_name="particle_measurements.csv",
        mime="text/csv",
    )

    diameter_column = "equivalent_diameter_um" if pixel_to_micron is not None else "equivalent_diameter_px"
    diameter_unit = "µm" if pixel_to_micron is not None else "px"
    diameters = measurements[diameter_column].to_numpy(dtype=float)
    summary = summarize_sizes(diameters)
    st.subheader(f"Number-weighted equivalent diameter statistics ({diameter_unit})")
    stat_columns = st.columns(5)
    for column, label, key in zip(
        stat_columns,
        ["Mean", "Median", "D10", "D50", "D90"],
        ["mean", "median", "d10", "d50", "d90"],
    ):
        value = summary[key]
        column.metric(label, "—" if value is None else f"{value:.3g} {diameter_unit}")

    st.subheader("Particle size distribution")
    if summary["count"] == 0:
        st.info("No particles remain after filtering, so the distributions are empty.")
    else:
        distribution = size_distribution(diameters)
        histogram, cdf = st.columns(2)
        histogram_figure = go.Figure(go.Histogram(
            x=diameters,
            nbinsx=min(30, max(1, int(np.ceil(np.sqrt(len(diameters)))))),
            name="Particles",
        ))
        histogram_figure.update_layout(
            xaxis_title=f"Equivalent circular diameter ({diameter_unit})",
            yaxis_title="Number of particles",
            height=360,
        )
        histogram.plotly_chart(histogram_figure, use_container_width=True)
        cdf_figure = go.Figure(go.Scatter(
            x=distribution["diameters"],
            y=distribution["cumulative_fraction"],
            mode="lines+markers",
            line_shape="hv",
            name="Cumulative fraction",
        ))
        cdf_figure.update_layout(
            xaxis_title=f"Equivalent circular diameter ({diameter_unit})",
            yaxis_title="Cumulative fraction",
            yaxis={"range": [0, 1], "tickformat": ".0%"},
            height=360,
        )
        cdf.plotly_chart(cdf_figure, use_container_width=True)

    st.subheader("Processing pipeline")
    stage_columns = st.columns(len(pipeline_images))
    for column, (caption, stage_image) in zip(stage_columns, pipeline_images):
        column.image(stage_image, caption=caption, use_container_width=True, clamp=True)

    figure = go.Figure()
    if method == "YOLOv8-seg":
        st.subheader("Particle count vs confidence")
        confidence_values = sorted(set([round(index / 20, 2) for index in range(1, 21)] + [yolo_confidence]))
        confidence_counts = [
            len(measure_particles(
                masks_to_label_mask(masks, confidences, image.shape, value),
                min_area_px=min_area_px,
                exclude_border=exclude_border,
            ))
            for value in confidence_values
        ]
        marked_count = confidence_counts[confidence_values.index(yolo_confidence)]
        figure.add_trace(go.Scatter(x=confidence_values, y=confidence_counts, mode="lines+markers", name="Count"))
        figure.add_trace(go.Scatter(
            x=[yolo_confidence], y=[marked_count], mode="markers", name="Current confidence",
            marker={"size": 12, "color": "red", "symbol": "diamond"},
        ))
        figure.add_vline(x=yolo_confidence, line_dash="dash", line_color="red")
        figure.update_layout(xaxis_title="Confidence", yaxis_title="Particle count", height=380)
    else:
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
            min_area_px,
            exclude_border,
        )
        marked_count = counts[thresholds.index(int(round(current_threshold)))]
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

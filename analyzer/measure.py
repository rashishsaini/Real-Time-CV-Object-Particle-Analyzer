"""Particle area, equivalent diameter, and rotated bounding-box measurements."""

import math

import cv2
import numpy as np
import pandas as pd


def measure_particles(label_mask, pixel_to_micron=None, min_area_px=0,
                      exclude_border=False):
    """Measure each nonzero label in a 2D integer mask.

    ``min_area_px`` is an inclusive lower bound in pixels squared. If
    ``pixel_to_micron`` is supplied in microns per pixel, corresponding area,
    equivalent diameter, and rotated-box dimensions are added in microns.
    Border exclusion removes labels touching any outer image edge.
    """
    labels = np.asarray(label_mask)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("label_mask must be a 2D integer array")
    if np.any(labels < 0):
        raise ValueError("label_mask labels must be nonnegative")
    if isinstance(min_area_px, bool) or not isinstance(min_area_px, (int, float)) or not math.isfinite(min_area_px) or min_area_px < 0:
        raise ValueError("min_area_px must be a finite nonnegative number")
    if pixel_to_micron is not None:
        if (isinstance(pixel_to_micron, bool) or not isinstance(pixel_to_micron, (int, float))
                or not math.isfinite(pixel_to_micron) or pixel_to_micron <= 0):
            raise ValueError("pixel_to_micron must be a finite positive number")
        pixel_to_micron = float(pixel_to_micron)
    if not isinstance(exclude_border, bool):
        raise ValueError("exclude_border must be a boolean")

    columns = ["particle_id", "area_px2", "equivalent_diameter_px",
               "rotated_width_px", "rotated_height_px"]
    if pixel_to_micron is not None:
        columns.extend(["area_um2", "equivalent_diameter_um",
                        "rotated_width_um", "rotated_height_um"])
    records = []
    for particle_id in np.unique(labels):
        if particle_id == 0:
            continue
        mask = labels == particle_id
        area = int(np.count_nonzero(mask))
        if area < min_area_px:
            continue
        if exclude_border and (
            np.any(mask[0, :]) or np.any(mask[-1, :])
            or np.any(mask[:, 0]) or np.any(mask[:, -1])
        ):
            continue
        points = cv2.findNonZero(mask.astype(np.uint8))
        if points is None:
            continue
        (_, _), (box_width, box_height), _ = cv2.minAreaRect(points)
        box_width, box_height = sorted((float(box_width), float(box_height)), reverse=True)
        diameter = 2.0 * math.sqrt(area / math.pi)
        row = {
            "particle_id": int(particle_id),
            "area_px2": area,
            "equivalent_diameter_px": diameter,
            "rotated_width_px": box_width,
            "rotated_height_px": box_height,
        }
        if pixel_to_micron is not None:
            row.update({
                "area_um2": area * pixel_to_micron ** 2,
                "equivalent_diameter_um": diameter * pixel_to_micron,
                "rotated_width_um": box_width * pixel_to_micron,
                "rotated_height_um": box_height * pixel_to_micron,
            })
        records.append(row)
    return pd.DataFrame(records, columns=columns)

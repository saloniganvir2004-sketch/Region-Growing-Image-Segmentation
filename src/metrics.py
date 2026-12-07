import cv2
import numpy as np


def region_metrics(mask):
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape
    area = int(np.count_nonzero(binary))

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    compactness = (
        float(4 * np.pi * area / (perimeter ** 2))
        if perimeter > 0 else 0.0
    )

    ys, xs = np.where(binary > 0)

    if area:
        bbox = {
            "x": int(xs.min()),
            "y": int(ys.min()),
            "width": int(xs.max() - xs.min() + 1),
            "height": int(ys.max() - ys.min() + 1),
        }
        centroid = {
            "x": float(xs.mean()),
            "y": float(ys.mean()),
        }
    else:
        bbox = {"x": 0, "y": 0, "width": 0, "height": 0}
        centroid = {"x": 0.0, "y": 0.0}

    return {
        "Area (pixels)": area,
        "Area (%)": float(area / binary.size * 100),
        "Perimeter (pixels)": perimeter,
        "Compactness": compactness,
        "Connected Regions": len(contours),
        "Bounding Box": bbox,
        "Centroid": centroid,
        "Image Width": width,
        "Image Height": height,
    }


def compare_masks(reference, predicted):
    reference = reference > 0
    predicted = predicted > 0

    if reference.shape != predicted.shape:
        raise ValueError("Masks must have identical dimensions.")

    intersection = np.logical_and(reference, predicted).sum()
    union = np.logical_or(reference, predicted).sum()

    dice = (
        2 * intersection / (reference.sum() + predicted.sum())
        if reference.sum() + predicted.sum() else 1.0
    )

    iou = intersection / union if union else 1.0

    return {
        "Dice": float(dice),
        "IoU": float(iou),
    }

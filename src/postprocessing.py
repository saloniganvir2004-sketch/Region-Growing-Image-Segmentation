import cv2
import numpy as np


def refine_mask(mask, operation="Opening", kernel_size=3):
    if mask is None or mask.size == 0:
        raise ValueError("Mask is empty.")

    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )

    operations = {
        "Opening": cv2.MORPH_OPEN,
        "Closing": cv2.MORPH_CLOSE,
        "Gradient": cv2.MORPH_GRADIENT,
        "Dilation": cv2.MORPH_DILATE,
        "Erosion": cv2.MORPH_ERODE,
    }

    if operation not in operations:
        raise ValueError(f"Unsupported operation: {operation}")

    return cv2.morphologyEx(mask, operations[operation], kernel)


def extract_boundaries(mask):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boundary = np.zeros_like(mask)
    cv2.drawContours(boundary, contours, -1, 255, 2)
    return boundary, contours

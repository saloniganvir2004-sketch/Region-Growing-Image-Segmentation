import cv2
import numpy as np


def preprocess_image(image, denoise=False, contrast=False):
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    result = image.copy()

    if denoise:
        result = cv2.bilateralFilter(result, 7, 50, 50)

    if contrast:
        lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)
        ).apply(l)
        result = cv2.cvtColor(
            cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB
        )

    return result

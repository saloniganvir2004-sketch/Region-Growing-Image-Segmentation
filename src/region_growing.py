import cv2
import numpy as np
from collections import deque


def prepare_image(image, color_space="LAB"):
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        return image.astype(np.float32)

    spaces = {
        "LAB": cv2.COLOR_RGB2LAB,
        "HSV": cv2.COLOR_RGB2HSV,
    }

    if color_space not in ("RGB", "LAB", "HSV"):
        raise ValueError(f"Unsupported color space: {color_space}")

    if color_space == "RGB":
        converted = image.copy()
    else:
        converted = cv2.cvtColor(image, spaces[color_space])

    return converted.astype(np.float32)


def get_neighbors(y, x, height, width, connectivity=8):
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    if connectivity == 8:
        offsets += [
            (-1, -1), (-1, 1),
            (1, -1), (1, 1)
        ]
    elif connectivity != 4:
        raise ValueError("Connectivity must be 4 or 8.")

    for dy, dx in offsets:
        ny, nx = y + dy, x + dx
        if 0 <= ny < height and 0 <= nx < width:
            yield ny, nx


def region_growing(
    image,
    seeds,
    tolerance=15,
    color_space="LAB",
    connectivity=8,
    mode="Fixed",
):
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if isinstance(seeds, tuple) and len(seeds) == 2 and isinstance(seeds[0], (int, np.integer)):
        seeds = [seeds]

    if not seeds:
        raise ValueError("At least one seed point is required.")

    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")

    height, width = image.shape[:2]
    converted = prepare_image(image, color_space)

    visited = np.zeros((height, width), dtype=bool)
    mask = np.zeros((height, width), dtype=np.uint8)

    queue = deque()
    seed_values = []

    for x, y in seeds:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Seed {(x, y)} is outside the image.")

        if not visited[y, x]:
            visited[y, x] = True
            queue.append((y, x))
            seed_values.append(converted[y, x].copy())

    reference = np.mean(seed_values, axis=0)

    while queue:
        y, x = queue.popleft()
        pixel = converted[y, x]

        if mode == "Fixed":
            distance = np.linalg.norm(pixel - reference)
        elif mode == "Floating":
            seed_distance = min(
                np.linalg.norm(pixel - value)
                for value in seed_values
            )
            distance = seed_distance
        else:
            raise ValueError("Mode must be Fixed or Floating.")

        if distance > tolerance:
            continue

        mask[y, x] = 255

        for ny, nx in get_neighbors(y, x, height, width, connectivity):
            if not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    segmented = cv2.bitwise_and(image, image, mask=mask)

    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)

    overlay[mask > 0] = (0, 255, 0)
    overlay = cv2.addWeighted(image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), 0.7, overlay, 0.3, 0)

    return {
        "mask": mask,
        "segmented": segmented,
        "overlay": overlay,
        "area_pixels": int(np.count_nonzero(mask)),
        "area_percentage": float(np.count_nonzero(mask) / mask.size * 100),
        "seed_points": list(seeds),
    }

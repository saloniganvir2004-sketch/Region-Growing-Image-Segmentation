import numpy as np
from src.region_growing import region_growing
from src.metrics import region_metrics, compare_masks
from src.postprocessing import refine_mask, extract_boundaries


def sample_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[25:75, 25:75] = [200, 100, 50]
    return image


def test_region_growing_detects_region():
    result = region_growing(sample_image(), [(50, 50)], tolerance=20)
    assert result["area_pixels"] > 0
    assert result["mask"].shape == (100, 100)


def test_region_growing_colour_spaces():
    for space in ["RGB", "LAB", "HSV"]:
        result = region_growing(
            sample_image(), [(50, 50)],
            tolerance=20, color_space=space
        )
        assert result["area_pixels"] > 0


def test_region_growing_connectivity():
    for connectivity in [4, 8]:
        result = region_growing(
            sample_image(), [(50, 50)], connectivity=connectivity
        )
        assert result["area_pixels"] > 0


def test_region_metrics():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    metrics = region_metrics(mask)
    assert metrics["Area (pixels)"] == 100


def test_mask_comparison():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    result = compare_masks(mask, mask)
    assert result["Dice"] == 1.0
    assert result["IoU"] == 1.0


def test_mask_refinement():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    refined = refine_mask(mask, operation="Opening", kernel_size=3)
    assert refined.shape == mask.shape


def test_boundary_extraction():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    boundary, contours = extract_boundaries(mask)
    assert boundary.shape == mask.shape
    assert len(contours) >= 1

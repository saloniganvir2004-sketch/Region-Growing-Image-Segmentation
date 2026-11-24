# Region Growing Image Segmentation

## Project Overview

This project implements seed-based Region Growing Image Segmentation using Python and OpenCV.

The algorithm identifies and segments connected image regions based on colour similarity to a user-selected seed point.

## Implemented Techniques

1. Image Upload
   - Supports uploading multiple images using Google Colab.

2. Seed Point Selection
   - Allows users to specify X and Y coordinates within the target object.

3. Region Growing
   - Uses OpenCV flood-fill operations in LAB colour space.

4. Tolerance Control
   - Provides adjustable colour similarity tolerance.

5. Segmentation Visualization
   - Original image with seed point.
   - Binary region mask.
   - Segmented image.
   - Segmentation overlay.

6. Segmented Area Calculation
   - Calculates the percentage of image pixels belonging to the segmented region.

## Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Google Colab

## Project Structure

Region-Growing-Image-Segmentation/
├── Region_Growing_Image_Segmentation.ipynb
├── README.md
└── requirements.txt

## Execution

1. Open the notebook in Google Colab or Jupyter Notebook.
2. Upload one or more images.
3. Enter the seed point coordinates.
4. Specify the tolerance value.
5. Execute the notebook cells sequentially.
6. Observe the segmentation results.


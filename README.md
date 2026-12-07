# RegionGrow Pro — Intelligent Image Segmentation Workbench

An interactive computer-vision workbench for region-growing image segmentation using Python, OpenCV and Streamlit.

## Features
- Interactive multi-seed selection
- RGB, LAB and HSV colour spaces
- Fixed and Floating growth strategies
- 4-neighbour and 8-neighbour connectivity
- Adjustable colour tolerance
- Bilateral denoising and CLAHE enhancement
- Morphological mask refinement
- Segmentation overlays and binary masks
- Boundary extraction and region analytics
- Colour-space comparison
- PNG and CSV exports

## Screenshots
### Segmentation Workbench
![Dashboard](docs/screenshots/regiongrow-dashboard.png)

### Region Analytics
![Analytics](docs/screenshots/regiongrow-analytics.png)

## Technology Stack
Python, OpenCV, NumPy, Streamlit, Plotly, Pandas, Matplotlib and pytest.

## Installation
    git clone https://github.com/saloniganvir2004-sketch/Region-Growing-Image-Segmentation.git
    cd Region-Growing-Image-Segmentation
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## Tests
    python -m pytest -q

## Author
**Saloni Ganvir**
MSc Artificial Intelligence & Data Analytics

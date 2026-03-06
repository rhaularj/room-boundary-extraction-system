# Floor Plan Room Extractor

Hybrid room-boundary extraction from floor-plan images combining **computer vision** (K-means colour clustering, Canny edge detection) with optional **deep-learning segmentation** (UNet++). The best method is selected automatically via a multi-metric scoring system.

## Features

- **CV pipeline** — K-means clustering + Canny edge-guided polygon extraction
- **ML pipeline** — UNet++ (ResNet-50 encoder) semantic segmentation
- **Hybrid mode** — ML predictions refined with CV edge separation
- **Auto-tuning** — exhaustive grid search over CV hyper-parameters
- **Multi-metric scoring** — coverage, edge alignment, fragmentation penalty, area balance
- **Export** — DXF (CAD), PNG visualisation, JSON metadata

## Project Structure

```
ml_floor_plan_project/
├── scripts/
│   └── hybrid_extractor/          # Main package
│       ├── __init__.py             # Public API
│       ├── __main__.py             # CLI entry-point
│       ├── models.py               # Dataclasses, constants, default config
│       ├── utils.py                # Geometry, image helpers, scoring
│       ├── cv.py                   # K-means segmentation + grid search
│       ├── ml.py                   # UNet++ inference + hybrid refinement
│       ├── export.py               # DXF / PNG / JSON output
│       └── extractor.py            # HybridRoomExtractor orchestrator
├── floor_plans/                    # Input floor-plan images / PDFs
├── training_data/                  # ML training data
├── outputs/                        # Extraction results (DXF, PNG, JSON)
├── production_output/              # Production-ready exports
├── cv_auto_results/                # CV grid-search results
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/) (Windows) — required for PDF input

## Installation

```bash
# Clone the repository
git clone (https://github.com/rhaularj/room-boundary-extraction-system)
cd room-boundary-extraction-system

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### Poppler setup (Windows only)

1. Download from <https://github.com/oschwartz10612/poppler-windows/releases/>
2. Extract to a known path (e.g. `C:\poppler\`)
3. Pass the `Library\bin` directory as `poppler_path` when initialising the extractor

## Quick Start

### Python API

```python
from hybrid_extractor import HybridRoomExtractor

extractor = HybridRoomExtractor(
    use_ml=False,              # True to enable UNet++ (requires trained model)
    poppler_path=r"C:\poppler\poppler-24.08.0\Library\bin",
)

result = extractor.process_image(
    "floor_plans/plan.pdf",
    auto_tune=True,            # Grid search for best CV parameters
    output_dir="outputs/",     # Saves DXF + PNG + JSON
)

print(result["best_method"])                  # e.g. "cv_auto"
print(result["best_result"]["score"])         # e.g. 0.6324
print(result["best_result"]["n_polygons"])    # e.g. 167
```

### CLI

```bash
cd scripts
python -m hybrid_extractor
```

Edit `__main__.py` to point at your input file and preferred settings.

## Usage Modes

| Mode | `use_ml` | Model needed? | Description |
|------|----------|---------------|-------------|
| **CV only** | `False` | No | K-means + edge detection with auto-tuned parameters |
| **ML only** | `True` | Yes | UNet++ semantic segmentation |
| **Hybrid** | `True` | Yes | ML predictions refined by CV edges — runs all three and picks the best |

### Using a trained model

```python
extractor = HybridRoomExtractor(
    model_path="checkpoints/best_model.pth",
    use_ml=True,
    num_classes=10,
    device="cuda",
)
```

The checkpoint can contain either a bare `state_dict` or a dict with a `model_state_dict` key.

## Scoring System

Each extraction result is scored with a weighted composite:

| Metric | Weight | Measures |
|--------|--------|----------|
| Coverage | 0.45 | Polygon area / foreground area |
| Edge alignment | 0.30 | Boundary overlap with Canny edges |
| Fragmentation penalty | 0.15 | 1 − (tiny-polygon ratio) |
| Area balance | 0.10 | 1 − normalised coefficient of variation |

## Output Files

After running with `output_dir`, you get:

| File | Description |
|------|-------------|
| `best_<timestamp>.dxf` | Room boundaries in DXF (CAD-ready) |
| `visualization_<timestamp>.png` | Input image with green polygon overlay |
| `metadata_<timestamp>.json` | Score, breakdown, method, polygon count |

## Configuration

Default CV grid-search parameters (in `models.py`):

```python
DEFAULT_PARAM_GRID = {
    "k_colors":        [8, 16],
    "canny_low":       [30, 50],
    "canny_high":      [150, 180],
    "morph_kernel":    [3, 5],
    "contour_epsilon": [0.003, 0.005],
    "room_min_area":   [500],
}
```

Pass a custom grid to override:

```python
result = extractor.process_image(
    "plan.pdf",
    auto_tune=True,
    output_dir="outputs/",
)
```

Or run a single parameter set directly:

```python
from hybrid_extractor.models import SegmentationParams
from hybrid_extractor.cv import run_cv_segmentation

params = SegmentationParams(k_colors=12, canny_low=40, canny_high=160)
output = run_cv_segmentation(image_array, params)
```

## License

This project is provided as-is for research and internal use.

# Solar Panel Fault Detection

A GUI application for detecting faults in solar panel images using YOLO deep learning model.

## Quick Start

### Windows:
```cmd
start.bat
```

### Linux/macOS:
```bash
python launch.py
```

## What the Smart Launcher Does

The `launch.py` script automatically:

1. ✅ **Checks Python version** (requires 3.8+)
2. ✅ **Detects missing dependencies** (torch, ultralytics, opencv, etc.)
3. ✅ **Installs missing packages** automatically
4. ✅ **Verifies CUDA availability** (for GPU acceleration)
5. ✅ **Checks for model file** (best.pt)
6. ✅ **Launches the GUI** when everything is ready

## Features

- **Select Image**: Choose solar panel images for analysis
- **Detect Faults**: Run YOLO model to detect defects
- **Toggle View**: Switch between original and annotated images
- **Clear**: Reset the interface
- **Detailed Results**: Shows confidence scores, bounding boxes, and class information

## Model Information

- **Model Type**: YOLO (You Only Look Once)
- **Classes Detected**:
  - Defective solar panels
  - Non-defective solar panels
  - Physical damages
- **Input Size**: 640x640 pixels
- **Supported Formats**: JPG, PNG, BMP, TIFF

## Requirements

- Python 3.8+
- Internet connection (for automatic dependency installation)
- 4GB+ RAM recommended
- NVIDIA GPU with CUDA (optional, for faster inference)

## Troubleshooting

If you encounter issues:

1. Make sure you're in the correct directory (SolarPanel-Fault)
2. Ensure `best.pt` model file is present
3. Check that Python 3.8+ is installed
4. Run `start.bat` (Windows) or `python launch.py` (Linux/macOS)

The smart launcher will handle all dependency installation automatically!
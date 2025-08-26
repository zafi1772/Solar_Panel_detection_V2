# Solar Panel Fault Detection

This project uses YOLO (You Only Look Once) to detect faults in solar panels from images.

## Features

- **File Chooser**: Select any image file for analysis
- **Real-time Detection**: Uses the trained `best.pt` model for inference
- **GUI Interface**: User-friendly tkinter-based interface
- **Detailed Results**: Shows detection confidence, bounding boxes, and class information

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the inference script:
```bash
python Infer.py
```

2. The GUI will open with the following options:
   - **Select Image**: Choose an image file to analyze
   - **Detect Faults**: Run the detection model on the selected image
   - **Clear**: Reset the interface

3. After selecting an image, click "Detect Faults" to run inference
4. Results will be displayed showing:
   - Number of detections
   - Class names
   - Confidence scores
   - Bounding box coordinates
   - Detection areas

## Model

The script uses the `best.pt` model file located in the project root directory. This model has been trained on solar panel fault detection data.

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff, .tif)

## Requirements

- Python 3.7+
- CUDA-compatible GPU (optional, for faster inference)
- See `requirements.txt` for full dependency list




# ECG Processing Pipeline

A complete pipeline for processing ECG images, including preprocessing, lead detection, labeling, cleanup, and digitization.

## Overview

This project provides an end-to-end solution for:
- ECG image preprocessing and binarization
- ROI detection using YOLO
- Lead labeling and correction
- Lead cleanup and separation
- Signal digitization

## Installation

1. Clone the repository:
```bash
git clone https://github.com/amirdkb/ECG-project.git
cd ECG-project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
ECG-project/
├── config/              # Configuration files
├── data/                # Data directories (raw, processed, outputs)
├── experiments/         # Experiment scripts
├── src/                 # Source code
│   ├── preprocessing/   # Image preprocessing modules
│   ├── yolo/           # YOLO detection implementation
│   ├── leads/          # Lead processing modules
│   ├── digitization/   # Signal digitization
│   ├── features/       # Feature extraction
│   └── models/         # Model definitions
└── requirements.txt    # Python dependencies
```

## Usage

### Run Complete Pipeline

```bash
python src/pipeline.py
```

The pipeline processes images from `data/raw/` and generates outputs in various subdirectories:
- `data/ecg_area/` - Extracted ECG areas
- `data/binary/` - Binarized images
- `data/yolo/` - YOLO detection results
- `data/corrected_labels/` - Corrected lead labels
- `data/separated_leads/` - Separated lead images
- `data/digitize_leads/` - Digitized signals (CSV format)

### Individual Steps

You can also run individual processing steps:
- Binarization: `python src/preprocessing/binarization.py`
- ROI Detection: `python src/preprocessing/roi_detection.py`
- Lead Labeling: `python src/leads/lead_labeling.py`
- Digitization: `python src/digitization/digitize_leads.py`

## Requirements

- Python 3.7+
- PyTorch 1.9+
- OpenCV 4.5+
- See `requirements.txt` for complete list

## Notes

- Place raw ECG images in `data/raw/` directory
- YOLO model weights should be placed in the project root or `src/yolo/` directory
- Output directories are created automatically during processing


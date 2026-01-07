import sys
import os
from pathlib import Path
import argparse
import torch

# Add the yolo directory to the path so we can import from it
# Get the project root (assuming we're in src/preprocessing)
project_root = Path(__file__).parent.parent.parent
yolo_dir = project_root / 'src' / 'yolo'
sys.path.insert(0, str(yolo_dir))

# Change to yolo directory temporarily for imports to work correctly
original_cwd = os.getcwd()
try:
    os.chdir(str(yolo_dir))
    from detect import detect, get_parser
finally:
    os.chdir(original_cwd)


def run_roi_detection(
    weights_path='src/yolo/best.pt',
    source_dir='data/binary',
    output_dir='data/yolo',
    conf_thres=0.5,
    img_size=640,
    save_conf=True
):
    """
    Run YOLO detection on images in source_dir and save results to output_dir.
    
    Args:
        weights_path (str): Path to YOLO model weights file
        source_dir (str): Directory containing input images
        output_dir (str): Directory to save detection results
        conf_thres (float): Confidence threshold for detections
        img_size (int): Image size for inference
        save_conf (bool): Whether to save confidence scores in labels
    """
    # Convert to absolute paths
    weights_path = Path(weights_path).resolve()
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    
    # Check if source directory exists
    if not source_dir.exists():
        print(f"Error: Source directory {source_dir} does not exist")
        return
    
    # Check if weights file exists (with multiple checks)
    weights_path_abs = weights_path.resolve()
    if not weights_path_abs.exists():
        print(f"Error: Weights file does not exist!")
        print(f"  Expected at: {weights_path_abs}")
        print(f"  Original path: {weights_path}")
        return
    
    # Verify file is readable
    try:
        file_size = weights_path_abs.stat().st_size
        if file_size < 1000:  # Less than 1KB is suspicious
            print(f"Warning: Weights file seems too small ({file_size} bytes)")
    except Exception as e:
        print(f"Warning: Could not verify weights file: {e}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create labels subdirectory
    labels_dir = output_dir / 'labels'
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Use absolute path string to avoid YOLO download attempts
    # YOLO's attempt_download converts to lowercase, so we need the exact path
    weights_path_str = str(weights_path_abs)
    
    # Create argparse namespace with detection parameters
    # Using the same structure as the command line arguments
    opt = argparse.Namespace(
        weights=[weights_path_str],  # Use absolute path string
        source=str(source_dir),
        img_size=img_size,
        conf_thres=conf_thres,
        iou_thres=0.45,
        device='',
        view_img=False,
        save_txt=True,  # Enable saving labels
        save_conf=save_conf,  # Save confidence scores in labels
        nosave=False,  # Save images with detections
        classes=None,
        agnostic_nms=False,
        augment=False,
        update=False,
        project=str(output_dir.parent),  # Parent directory for project
        name=output_dir.name,  # Use output_dir name as experiment name
        exist_ok=True,  # Overwrite existing results
        no_trace=False
    )
    
    print(f"Starting ROI detection...")
    print(f"  Weights: {weights_path_str}")
    print(f"  Source: {source_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Confidence threshold: {conf_thres}")
    print(f"  Image size: {img_size}")
    print(f"  Save labels: True")
    print(f"  Save confidence: {save_conf}")
    print(f"{'='*60}")
    
    # Run detection
    with torch.no_grad():
        detect(opt)
    
    print(f"\n{'='*60}")
    print(f"ROI detection complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Labels saved to: {labels_dir}")


if __name__ == "__main__":
    # Default configuration matching the sample command
    # python yolov7/detect.py --weights yolov7/best_ecg_area.pt --conf 0.5 --img-size 640 --source test --save-txt
    
    # Get project root directory
    project_root = Path(__file__).parent.parent.parent
    
    # Check for best_ecg_area.pt first, fallback to best.pt
    weights_candidates = [
        project_root / 'src' / 'yolo' / 'best_ecg_area.pt',
        project_root / 'src' / 'yolo' / 'best.pt',
        project_root / 'best.pt'
    ]
    
    weights_path = None
    for candidate in weights_candidates:
        if candidate.exists():
            weights_path = candidate
            break
    
    if weights_path is None:
        print("Warning: No weights file found. Using default path: src/yolo/best.pt")
        weights_path = project_root / 'src' / 'yolo' / 'best.pt'
    
    # Run detection with paths relative to project root
    run_roi_detection(
        weights_path=str(weights_path),
        source_dir=str(project_root / 'data' / 'binary'),
        output_dir=str(project_root / 'data' / 'yolo'),
        conf_thres=0.5,
        img_size=640,
        save_conf=True
    )


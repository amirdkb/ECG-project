"""
Complete ECG processing pipeline.
Runs all preprocessing, detection, labeling, cleanup, and digitization steps in sequence.
"""
import sys
import os
from pathlib import Path

# Add src to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

# Import all processing modules
from preprocessing.binarization import process_directory as binarize_directory
from preprocessing.roi_detection import run_roi_detection
from leads.lead_labeling import process_directory as label_leads
from leads.lead_cleanup import process_directory as cleanup_leads
from digitization.digitize_leads import process_directory as digitize_leads


def extract_ecg_area_step(input_dir: str, output_dir: str):
    """Step 1: Extract ECG area from raw images."""
    import cv2
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    CROP_RIGHT = 1450
    CROP_LEFT = 200
    CROP_TOP = 60
    CROP_BOTTOM = 70
    
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
        image_files.extend(input_path.glob(f'*{ext}'))
        image_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"\n{'='*70}")
    print("STEP 1: Extracting ECG Area")
    print(f"{'='*70}")
    print(f"Processing {len(image_files)} images...")
    
    processed = 0
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w, c = img.shape
        
        if w <= CROP_RIGHT + CROP_LEFT or h <= CROP_TOP + CROP_BOTTOM:
            print(f"Skipping {img_path.name}: dimensions too small")
            continue
        
        cropped_img = img[CROP_TOP:h - CROP_BOTTOM, CROP_LEFT:w - CROP_RIGHT, :]
        output_path_img = output_path / img_path.name
        cv2.imwrite(str(output_path_img), cropped_img)
        processed += 1
        print(f"  ✓ Cropped {img_path.name}: new size = {cropped_img.shape}")
    
    print(f"\n✓ Extracted ECG areas: {processed}/{len(image_files)} images saved to: {output_dir}")


def run_complete_pipeline(
    raw_images_dir: str = 'data/raw',
    project_root: Path = None
):
    """
    Run the complete ECG processing pipeline.
    
    Pipeline steps:
    1. Extract ECG area (data/raw -> data/ecg_area)
    2. Binarization (data/ecg_area -> data/binary)
    3. ROI Detection (data/binary -> data/yolo)
    4. Lead Labeling (data/yolo -> data/corrected_labels)
    5. Lead Cleanup (data/binary + data/corrected_labels -> data/separated_leads)
    6. Digitization (data/binary + data/corrected_labels -> data/digitize_leads)
    
    Args:
        raw_images_dir: Directory containing raw ECG images
        project_root: Project root directory (auto-detected if None)
    """
    if project_root is None:
        project_root = Path(__file__).parent.parent
    
    project_root = Path(project_root)
    
    # Define all directories
    dirs = {
        'raw': project_root / raw_images_dir,
        'ecg_area': project_root / 'data' / 'ecg_area',
        'binary': project_root / 'data' / 'binary',
        'yolo': project_root / 'data' / 'yolo',
        'yolo_labels': project_root / 'data' / 'yolo' / 'labels',
        'corrected_labels': project_root / 'data' / 'corrected_labels',
        'corrected_labels_labels': project_root / 'data' / 'corrected_labels' / 'labels',
        'separated_leads': project_root / 'data' / 'separated_leads',
        'digitize_leads': project_root / 'data' / 'digitize_leads'
    }
    
    # Create all output directories
    for dir_path in dirs.values():
        if dir_path.is_file():
            continue
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("ECG PROCESSING PIPELINE")
    print("="*70)
    print(f"Project root: {project_root}")
    print(f"Raw images: {dirs['raw']}")
    print("\nStarting pipeline...")
    
    # Step 1: Extract ECG Area
    try:
        extract_ecg_area_step(
            str(dirs['raw']),
            str(dirs['ecg_area'])
        )
    except Exception as e:
        print(f"✗ Error in Step 1: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Binarization
    try:
        print(f"\n{'='*70}")
        print("STEP 2: Binarization")
        print(f"{'='*70}")
        binarize_directory(
            str(dirs['ecg_area']),
            output_dir=str(dirs['binary']),
            show_plot=False,
            keep_original_name=True
        )
    except Exception as e:
        print(f"✗ Error in Step 2: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: ROI Detection (YOLO)
    try:
        print(f"\n{'='*70}")
        print("STEP 3: ROI Detection (YOLO)")
        print(f"{'='*70}")
        
        # Find weights file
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
            print("✗ Error: No YOLO weights file found!")
            return
        
        run_roi_detection(
            weights_path=str(weights_path),
            source_dir=str(dirs['binary']),
            output_dir=str(dirs['yolo']),
            conf_thres=0.5,
            img_size=640,
            save_conf=True
        )
    except Exception as e:
        print(f"✗ Error in Step 3: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 4: Lead Labeling
    try:
        print(f"\n{'='*70}")
        print("STEP 4: Lead Labeling")
        print(f"{'='*70}")
        label_leads(
            str(dirs['yolo']),
            str(dirs['corrected_labels'])
        )
    except Exception as e:
        print(f"✗ Error in Step 4: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 5: Lead Cleanup
    try:
        print(f"\n{'='*70}")
        print("STEP 5: Lead Cleanup & Separation")
        print(f"{'='*70}")
        cleanup_leads(
            str(dirs['binary']),
            str(dirs['corrected_labels_labels']),
            str(dirs['separated_leads'])
        )
    except Exception as e:
        print(f"✗ Error in Step 5: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 6: Digitization
    try:
        print(f"\n{'='*70}")
        print("STEP 6: Digitization")
        print(f"{'='*70}")
        digitize_leads(
            str(dirs['binary']),
            str(dirs['corrected_labels_labels']),
            str(dirs['digitize_leads'])
        )
    except Exception as e:
        print(f"✗ Error in Step 6: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Final summary
    print(f"\n{'='*70}")
    print("PIPELINE COMPLETE!")
    print(f"{'='*70}")
    print("\nOutput directories:")
    print(f"  • ECG Areas: {dirs['ecg_area']}")
    print(f"  • Binary Images: {dirs['binary']}")
    print(f"  • YOLO Detections: {dirs['yolo']}")
    print(f"  • Corrected Labels: {dirs['corrected_labels']}")
    print(f"  • Separated Leads: {dirs['separated_leads']}")
    print(f"  • Digitized Signals: {dirs['digitize_leads']}")
    print(f"\n{'='*70}")


if __name__ == "__main__":
    # Run the complete pipeline
    run_complete_pipeline(raw_images_dir='data/raw')


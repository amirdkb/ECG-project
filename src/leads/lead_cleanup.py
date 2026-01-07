import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import os

try:
    from skimage.graph import route_through_array
except ImportError:
    try:
        from scipy.ndimage import route_through_array
    except ImportError:
        print("Warning: route_through_array not found. Install scikit-image: pip install scikit-image")
        route_through_array = None


def parse_yolo_labels(label_path: str) -> Dict[int, List[float]]:
    """Parse YOLO format label file and return dict mapping class_id to bbox."""
    labels = {}
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                class_id = int(parts[0])
                bbox = [float(x) for x in parts[1:]]
                labels[class_id] = bbox
    return labels


def denormalize_bbox(bbox: List[float], img_width: int, img_height: int) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO bbox to pixel coordinates (x, y, w, h)."""
    x_center, y_center, width, height = bbox
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height
    return int(x_center_px), int(y_center_px), int(width_px), int(height_px)


def extract_lead_region(img: np.ndarray, bbox: List[float]) -> np.ndarray:
    """Extract a lead region from image based on bounding box."""
    img_height, img_width = img.shape[:2]
    x_center, y_center, width, height = denormalize_bbox(bbox, img_width, img_height)
    
    # Convert center coordinates to top-left corner
    x = int(x_center - width / 2)
    y = int(y_center - height / 2)
    w = int(width)
    h = int(height)
    
    # Ensure coordinates are within image bounds
    x = max(0, min(x, img_width - 1))
    y = max(0, min(y, img_height - 1))
    w = min(w, img_width - x)
    h = min(h, img_height - y)
    
    # Extract region
    if len(img.shape) == 3:
        region = img[y:y+h, x:x+w, :]
    else:
        region = img[y:y+h, x:x+w]
    
    return region


def connect_signal(img: np.ndarray) -> np.ndarray:
    """
    Connect broken signal lines using shortest path algorithm.
    
    Args:
        img: Binary image (0 = signal, 255 = background)
    
    Returns:
        Connected signal image
    """
    if route_through_array is None:
        # Fallback: return original image if route_through_array is not available
        return img.copy()
    
    # Create cost array: low cost for signal pixels, high cost for background
    cost = np.where(img == 0, 1, 50).astype(np.float32)
    
    # Find signal pixels
    signal_pixels = np.where(img == 0)
    if len(signal_pixels[0]) == 0:
        return img.copy()
    
    ys, xs = signal_pixels
    
    # Define start/end automatically (leftmost & rightmost signal)
    if len(xs) == 0:
        return img.copy()
    
    start_idx = xs.argmin()
    end_idx = xs.argmax()
    start = (ys[start_idx], xs.min())
    end = (ys[end_idx], xs.max())
    
    try:
        path, _ = route_through_array(
            cost,
            start,
            end,
            fully_connected=True
        )
        
        # Create path image with black signal on white background
        path_img = np.ones_like(img, dtype=np.uint8) * 255  # start with white
        for r, c in path:
            if 0 <= r < img.shape[0] and 0 <= c < img.shape[1]:
                path_img[r, c] = 0  # set signal/path to black
        
        # Merge original signal with connected path
        result = np.minimum(img, path_img)
        return result
    except Exception as e:
        print(f"Warning: Could not connect signal: {e}")
        return img.copy()


def cleanup_lead(lead_img: np.ndarray) -> np.ndarray:
    """
    Clean up a lead image by connecting broken signal lines.
    
    Args:
        lead_img: Extracted lead region (binary image)
    
    Returns:
        Cleaned lead image
    """
    # Ensure binary image
    if len(lead_img.shape) == 3:
        # Convert to grayscale if needed
        lead_img = cv2.cvtColor(lead_img, cv2.COLOR_BGR2GRAY)
    
    # Apply signal connection
    cleaned = connect_signal(lead_img)
    
    return cleaned


def process_image_leads(image_path: Path, label_path: Path, output_base_dir: Path, 
                       class_to_name: Dict[int, str]) -> None:
    """
    Process a single image: extract and save all leads.
    
    Args:
        image_path: Path to input image
        label_path: Path to corresponding label file
        output_base_dir: Base directory for output
        class_to_name: Mapping from class_id to lead name
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    # Convert to grayscale if needed (for binary images)
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()
    
    # Parse labels
    labels = parse_yolo_labels(str(label_path))
    
    # Create output directory for this image
    image_stem = image_path.stem
    image_output_dir = output_base_dir / image_stem
    image_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract and save each lead
    for class_id, bbox in labels.items():
        lead_name = class_to_name.get(class_id, f"lead_{class_id}")
        
        # Extract lead region
        lead_region = extract_lead_region(img_gray, bbox)
        
        if lead_region.size == 0:
            print(f"  Warning: Empty region for {lead_name}, skipping...")
            continue
        
        # Clean up the lead
        cleaned_lead = cleanup_lead(lead_region)
        
        # Save lead
        output_path = image_output_dir / f"{lead_name}.png"
        cv2.imwrite(str(output_path), cleaned_lead)


def process_directory(input_images_dir: str, input_labels_dir: str, output_dir: str):
    """
    Process all images and extract separated leads.
    
    Args:
        input_images_dir: Directory containing images (e.g., 'data/binary')
        input_labels_dir: Directory containing label files (e.g., 'data/corrected_labels/labels')
        output_dir: Directory to save separated leads (e.g., 'data/separated_leads')
    """
    input_images_path = Path(input_images_dir)
    input_labels_path = Path(input_labels_dir)
    output_path = Path(output_dir)
    
    # Check if directories exist
    if not input_images_path.exists():
        print(f"Error: Input images directory {input_images_dir} does not exist")
        return
    
    if not input_labels_path.exists():
        print(f"Error: Input labels directory {input_labels_dir} does not exist")
        return
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Class ID to lead name mapping (from lead_labeling.py)
    class_to_name = {
        0: 'I', 1: 'II', 2: 'III', 3: 'aVR', 4: 'aVL', 5: 'aVF',
        6: 'V1', 7: 'V2', 8: 'V3', 9: 'V4', 10: 'V5', 11: 'V6',
        12: 'Rhy'
    }
    
    # Supported image formats
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    
    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_images_path.glob(f'*{ext}'))
        image_files.extend(input_images_path.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_images_dir}")
        return
    
    print(f"Found {len(image_files)} images in {input_images_dir}")
    print(f"{'='*70}")
    
    processed_count = 0
    failed_count = 0
    
    # Process each image
    for img_path in image_files:
        # Find corresponding label file (match by stem name)
        label_name = img_path.stem + '.txt'
        label_path = input_labels_path / label_name
        
        if not label_path.exists():
            print(f"\nWarning: Label file not found for {img_path.name}, skipping...")
            failed_count += 1
            continue
        
        print(f"\nProcessing: {img_path.name}")
        
        try:
            process_image_leads(img_path, label_path, output_path, class_to_name)
            processed_count += 1
            print(f"  ✓ Processed successfully")
        except Exception as e:
            print(f"  ✗ Error processing {img_path.name}: {e}")
            failed_count += 1
        
        print(f"{'-'*70}")
    
    print(f"\n{'='*70}")
    print(f"Processing complete!")
    print(f"  Successfully processed: {processed_count} images")
    print(f"  Failed: {failed_count} images")
    print(f"  Separated leads saved to: {output_path}")


if __name__ == "__main__":
    # Get project root directory
    project_root = Path(__file__).parent.parent.parent
    
    # Process all images from data/binary and labels from data/corrected_labels/labels
    input_images_directory = str(project_root / 'data' / 'binary')
    input_labels_directory = str(project_root / 'data' / 'corrected_labels' / 'labels')
    output_directory = str(project_root / 'data' / 'separated_leads')
    
    process_directory(input_images_directory, input_labels_directory, output_directory)

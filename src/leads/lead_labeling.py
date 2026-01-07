import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import os


def parse_yolo_labels(label_path: str) -> List[List[float]]:
    """Parse YOLO format label file."""
    labels = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                # Handle both 5-value (standard) and 6-value (with confidence) formats
                if len(parts) >= 5:
                    # Take only first 5 values: class_id, x_center, y_center, width, height
                    labels.append([int(parts[0])] + [float(x) for x in parts[1:5]])
    return labels


def denormalize_bbox(bbox: List[float], img_width: int, img_height: int) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO bbox to pixel coordinates."""
    x_center, y_center, width, height = bbox
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height
    return x_center_px, y_center_px, width_px, height_px


def normalize_bbox(x_center: float, y_center: float, width: float, height: float, 
                   img_width: int, img_height: int) -> List[float]:
    """Convert pixel coordinates to normalized YOLO format."""
    return [
        x_center / img_width,
        y_center / img_height,
        width / img_width,
        height / img_height
    ]


def create_grid_lines(img_width: int, img_height: int) -> Tuple[List[float], List[float]]:
    """Create 7 horizontal and 2 vertical grid lines with equal spacing."""
    # For 7 horizontal lines: first at height/14, then every height/7, last at 13*height/14
    spacing_h = img_height / 7
    h_lines = [spacing_h / 2 + i * spacing_h for i in range(7)]
    
    # For 2 vertical lines: at width/4 and 3*width/4 (dividing into 2 columns)
    spacing_v = img_width / 2
    v_lines = [spacing_v / 2, spacing_v / 2 + spacing_v]
    
    return h_lines, v_lines


def get_grid_centers(h_lines: List[float], v_lines: List[float]) -> Dict[str, Tuple[float, float]]:
    """Get expected centers for each lead based on grid intersections."""
    lead_names_left = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF']
    lead_names_right = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    centers = {}
    
    # Left column (first 6 horizontal lines, first vertical line)
    for i, name in enumerate(lead_names_left):
        centers[name] = (v_lines[0], h_lines[i])
    
    # Right column (first 6 horizontal lines, second vertical line)
    for i, name in enumerate(lead_names_right):
        centers[name] = (v_lines[1], h_lines[i])
    
    return centers


def assign_leads_to_names(lead_bboxes: List[List[float]], grid_centers: Dict[str, Tuple[float, float]],
                          h_lines: List[float], img_width: int, img_height: int) -> Dict[str, Optional[List[float]]]:
    """Assign detected lead boundaries to lead names based on proximity to grid centers."""
    result = {name: None for name in grid_centers.keys()}
    result['Rhy'] = None
    
    used_indices = set()
    threshold = (h_lines[1] - h_lines[0]) / 2  # Half distance between lines
    
    # Separate rhythm leads (near 7th horizontal line)
    rhythm_y = h_lines[6]
    rhythm_leads = []
    regular_leads = []
    
    for i, bbox in enumerate(lead_bboxes):
        _, x_center, y_center, width, height = bbox
        x_px, y_px, w_px, h_px = denormalize_bbox([x_center, y_center, width, height], 
                                                    img_width, img_height)
        
        # Check if it's a rhythm lead
        if abs(y_px - rhythm_y) < threshold:
            rhythm_leads.append((i, x_px, y_px, w_px, h_px, bbox))
        else:
            regular_leads.append((i, x_px, y_px, w_px, h_px, bbox))
    
    # Assign regular leads to names based on closest grid center
    for name, (center_x, center_y) in grid_centers.items():
        min_dist = float('inf')
        best_idx = None
        best_bbox = None
        
        for i, x_px, y_px, w_px, h_px, bbox in regular_leads:
            if i in used_indices:
                continue
            
            dist = np.sqrt((x_px - center_x)**2 + (y_px - center_y)**2)
            if dist < min_dist:
                min_dist = dist
                best_idx = i
                best_bbox = bbox[1:]  # Remove class label
        
        if best_idx is not None and min_dist < threshold * 2:  # Reasonable threshold
            result[name] = best_bbox
            used_indices.add(best_idx)
    
    # Merge rhythm leads
    if rhythm_leads:
        rhythm_bboxes = [bbox[1:] for _, _, _, _, _, bbox in rhythm_leads]
        result['Rhy'] = merge_rhythm_leads(rhythm_bboxes)
    
    return result


def merge_rhythm_leads(rhythm_bboxes: List[List[float]]) -> List[float]:
    """Merge multiple rhythm lead detections into one."""
    if len(rhythm_bboxes) == 1:
        return rhythm_bboxes[0]
    
    # Convert to corners for merging
    min_x = min(bbox[0] - bbox[2]/2 for bbox in rhythm_bboxes)
    max_x = max(bbox[0] + bbox[2]/2 for bbox in rhythm_bboxes)
    min_y = min(bbox[1] - bbox[3]/2 for bbox in rhythm_bboxes)
    max_y = max(bbox[1] + bbox[3]/2 for bbox in rhythm_bboxes)
    
    # Convert back to center format
    new_x = (min_x + max_x) / 2
    new_y = (min_y + max_y) / 2
    new_w = max_x - min_x
    new_h = max_y - min_y
    
    return [new_x, new_y, new_w, new_h]


def align_column_widths(lead_dict: Dict[str, Optional[List[float]]], 
                        img_width: int, img_height: int) -> Dict[str, Optional[List[float]]]:
    """Align widths of leads in each column."""
    left_leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF']
    right_leads = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    def align_column(lead_names: List[str]):
        # Get all valid leads in this column
        valid_leads = [(name, lead_dict[name]) for name in lead_names if lead_dict[name] is not None]
        if not valid_leads:
            return
        
        # Convert to pixel coordinates
        leads_px = []
        for name, bbox in valid_leads:
            x_c, y_c, w, h = denormalize_bbox(bbox, img_width, img_height)
            leads_px.append((name, x_c, y_c, w, h))
        
        # Find union of widths (min left edge, max right edge)
        min_left = min(x_c - w/2 for _, x_c, _, w, _ in leads_px)
        max_right = max(x_c + w/2 for _, x_c, _, w, _ in leads_px)
        new_width = max_right - min_left
        new_x_center = (min_left + max_right) / 2
        
        # Apply to all leads in column
        for name, _, y_c, _, h in leads_px:
            lead_dict[name] = normalize_bbox(new_x_center, y_c, new_width, h, 
                                            img_width, img_height)
    
    align_column(left_leads)
    align_column(right_leads)
    
    return lead_dict


def align_rhythm_width(lead_dict: Dict[str, Optional[List[float]]], 
                       img_width: int, img_height: int) -> Dict[str, Optional[List[float]]]:
    """Align rhythm lead width to span from left column start to right column end."""
    if lead_dict['Rhy'] is None:
        return lead_dict
    
    left_leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF']
    right_leads = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    # Get left edge from left column
    left_bbox = next((lead_dict[name] for name in left_leads if lead_dict[name] is not None), None)
    right_bbox = next((lead_dict[name] for name in right_leads if lead_dict[name] is not None), None)
    
    if left_bbox is None or right_bbox is None:
        return lead_dict
    
    # Convert to pixels
    left_x, _, left_w, _ = denormalize_bbox(left_bbox, img_width, img_height)
    right_x, _, right_w, _ = denormalize_bbox(right_bbox, img_width, img_height)
    rhy_x, rhy_y, _, rhy_h = denormalize_bbox(lead_dict['Rhy'], img_width, img_height)
    
    # Calculate new width
    left_edge = left_x - left_w / 2
    right_edge = right_x + right_w / 2
    new_width = right_edge - left_edge
    new_x_center = (left_edge + right_edge) / 2
    
    lead_dict['Rhy'] = normalize_bbox(new_x_center, rhy_y, new_width, rhy_h, 
                                     img_width, img_height)
    
    return lead_dict


def process_ecg_labels(image_path: str, label_path: str) -> Dict[str, Optional[List[float]]]:
    """Main processing function."""
    # Read image
    img = cv2.imread(image_path)
    img_height, img_width = img.shape[:2]
    
    # Parse labels
    labels = parse_yolo_labels(label_path)
    
    # Filter only class 0 (lead boundaries)
    lead_bboxes = [label for label in labels if label[0] == 0]
    
    # Create grid
    h_lines, v_lines = create_grid_lines(img_width, img_height)
    
    # Get expected centers
    grid_centers = get_grid_centers(h_lines, v_lines)
    
    # Assign leads to names
    lead_dict = assign_leads_to_names(lead_bboxes, grid_centers, h_lines, img_width, img_height)
    
    # Align column widths
    lead_dict = align_column_widths(lead_dict, img_width, img_height)
    
    # Align rhythm width
    lead_dict = align_rhythm_width(lead_dict, img_width, img_height)
    
    return lead_dict


def visualize_results(image_path: str, lead_dict: Dict[str, Optional[List[float]]], 
                     output_path: str = 'output_visualization.png', verbose: bool = True):
    """Visualize the corrected lead boundaries on the image."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_height, img_width = img.shape[:2]
    
    fig, ax = plt.subplots(1, figsize=(15, 10))
    ax.imshow(img)
    
    colors = plt.cm.tab20(np.linspace(0, 1, 13))
    
    for i, (name, bbox) in enumerate(lead_dict.items()):
        if bbox is None:
            continue
        
        x_c, y_c, w, h = denormalize_bbox(bbox, img_width, img_height)
        
        # Convert center coordinates to top-left corner
        x = x_c - w / 2
        y = y_c - h / 2
        
        rect = patches.Rectangle((x, y), w, h, linewidth=2, 
                                edgecolor=colors[i], facecolor='none')
        ax.add_patch(rect)
        
        # Add label
        ax.text(x, y - 10, name, color=colors[i], fontsize=12, 
               fontweight='bold', bbox=dict(boxstyle='round', 
               facecolor='white', alpha=0.7))
    
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    if verbose:
        print(f"Visualization saved to {output_path}")


def save_corrected_labels(lead_dict: Dict[str, Optional[List[float]]], 
                         output_path: str = 'corrected_labels.txt', verbose: bool = True):
    """Save corrected labels in YOLO format."""
    # Map lead names to class IDs (you can customize this)
    name_to_class = {
        'I': 0, 'II': 1, 'III': 2, 'aVR': 3, 'aVL': 4, 'aVF': 5,
        'V1': 6, 'V2': 7, 'V3': 8, 'V4': 9, 'V5': 10, 'V6': 11,
        'Rhy': 12
    }
    
    with open(output_path, 'w') as f:
        for name in ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                     'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'Rhy']:
            if lead_dict[name] is not None:
                class_id = name_to_class[name]
                bbox = lead_dict[name]
                f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    if verbose:
        print(f"Corrected labels saved to {output_path}")


def process_directory(input_dir: str, output_dir: str):
    """
    Process all images in input_dir and save corrected labels and visualizations to output_dir.
    
    Args:
        input_dir (str): Directory containing images and labels subfolder (e.g., 'data/yolo')
        output_dir (str): Directory to save corrected labels and visualizations (e.g., 'data/corrected_labels')
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    labels_input_dir = input_path / 'labels'
    
    # Check if input directory exists
    if not input_path.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        return
    
    if not labels_input_dir.exists():
        print(f"Error: Labels directory {labels_input_dir} does not exist")
        return
    
    # Create output directories
    output_path.mkdir(parents=True, exist_ok=True)
    labels_output_dir = output_path / 'labels'
    labels_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Supported image formats
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    
    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f'*{ext}'))
        image_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images in {input_dir}")
    print(f"{'='*70}")
    
    processed_count = 0
    failed_count = 0
    
    # Process each image
    for img_path in image_files:
        # Find corresponding label file
        label_name = img_path.stem + '.txt'
        label_path = labels_input_dir / label_name
        
        if not label_path.exists():
            print(f"\nWarning: Label file not found for {img_path.name}, skipping...")
            failed_count += 1
            continue
        
        print(f"\nProcessing: {img_path.name}")
        
        try:
            # Process the labels
            corrected_leads = process_ecg_labels(str(img_path), str(label_path))
            
            # Save corrected labels
            output_label_path = labels_output_dir / label_name
            save_corrected_labels(corrected_leads, str(output_label_path), verbose=False)
            
            # Save visualization
            output_viz_path = output_path / f"{img_path.stem}_visualization.png"
            visualize_results(str(img_path), corrected_leads, str(output_viz_path), verbose=False)
            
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
    print(f"  Corrected labels saved to: {labels_output_dir}")
    print(f"  Visualizations saved to: {output_path}")


# Example usage
if __name__ == "__main__":
    # Get project root directory
    project_root = Path(__file__).parent.parent.parent
    
    # Process all images from data/yolo and save to data/corrected_labels
    input_directory = str(project_root / 'data' / 'yolo')
    output_directory = str(project_root / 'data' / 'corrected_labels')
    
    process_directory(input_directory, output_directory)
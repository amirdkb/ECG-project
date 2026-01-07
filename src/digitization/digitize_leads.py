import cv2
import numpy as np
import pandas as pd
from pathlib import Path


class SimpleECGDigitizer:
    """Simplified ECG digitizer with median amplitude method."""

    def __init__(self, ecg_duration_sec=5.0,
                 voltage_time_ratio=0.0025):
        self.ecg_duration_sec = ecg_duration_sec
        self.voltage_time_ratio = voltage_time_ratio

    def load_labels(self, txt_path):
        """Load bounding boxes from YOLO format txt file."""
        bboxes = []
        class_ids = []

        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_ids.append(int(parts[0]))
                    bboxes.append([float(x) for x in parts[1:5]])

        return np.array(bboxes), np.array(class_ids)

    def bbox_to_pixels(self, bbox, img_height, img_width):
        """Convert normalized YOLO bbox to pixel coordinates."""
        x_center, y_center, width, height = bbox

        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height

        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        return x1, y1, x2, y2

    def extract_signal(self, roi, lead_name):
        """Extract signal from ROI using median method."""
        # ROI is already cleaned from previous steps, use directly
        roi_processed = roi.copy()

        # Count signal pixels
        signal_pixels = np.sum(roi_processed == 0)
        total_pixels = roi_processed.size
        print(
            f"  {lead_name}: Signal pixels: {signal_pixels}/{total_pixels} ({100 * signal_pixels / total_pixels:.1f}%)")

        x_coords = []
        y_coords = []

        # Scan column by column
        for col in range(roi_processed.shape[1]):
            column = roi_processed[:, col]
            signal_rows = np.where(column == 0)[
                0]  # Black pixels are signal

            if len(signal_rows) > 0:
                median_y = np.median(signal_rows)
                x_coords.append(col)
                y_coords.append(median_y)

        print(f"    Extracted {len(x_coords)} points")

        return np.array(x_coords), np.array(y_coords)

    def pixels_to_signal(self, x_pixels, y_pixels, roi_height,
                         roi_width, time_res, voltage_res):
        """Convert pixel coordinates to time and voltage."""
        # Time in seconds - based on actual signal width
        actual_duration = roi_width * time_res
        time = x_pixels * time_res

        # Voltage in mV (flip y-axis and center around middle)
        y_centered = (roi_height / 2) - y_pixels
        voltage = y_centered * voltage_res

        return time, voltage, actual_duration

    def digitize(self, image_path, labels_path):
        """Main digitization function."""
        # Load image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")

        img_height, img_width = img.shape
        print(f"Image size: {img_width}x{img_height}")

        # Load labels
        bboxes, class_ids = self.load_labels(labels_path)
        print(f"Found {len(bboxes)} leads")

        # Lead names
        lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                      'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'Rhy']

        # Find widest lead width for resolution calculation (excluding rhythm)
        # Rhythm lead is not needed for duration calculation
        widths = []
        for bbox, class_id in zip(bboxes, class_ids):
            # Skip rhythm lead (class 12) for width calculation
            if class_id != 12:
                x1, y1, x2, y2 = self.bbox_to_pixels(bbox, img_height,
                                                     img_width)
                widths.append(x2 - x1)
        
        if len(widths) == 0:
            raise ValueError("No regular leads found for resolution calculation")
        
        widest_width = max(widths)

        # Calculate resolutions
        time_res = self.ecg_duration_sec / widest_width  # seconds per pixel
        time_res_ms = time_res * 1000  # ms per pixel
        voltage_res = time_res_ms * self.voltage_time_ratio  # mV per pixel

        print(f"\nResolutions:")
        print(f"  Time: {time_res_ms:.4f} ms/pixel")
        print(f"  Voltage: {voltage_res:.6f} mV/pixel\n")

        # Extract all leads
        regular_signals = {}  # Non-rhythm leads
        rhythm_signal = None

        for bbox, class_id in zip(bboxes, class_ids):
            lead_name = lead_names[class_id]

            # Get ROI
            x1, y1, x2, y2 = self.bbox_to_pixels(bbox, img_height,
                                                 img_width)
            roi = img[y1:y2, x1:x2]
            roi_height = y2 - y1

            # Extract signal
            x_pix, y_pix = self.extract_signal(roi, lead_name)

            if len(x_pix) == 0:
                print(f"  Warning: No signal found for {lead_name}")
                continue

            # Convert to time and voltage
            roi_width = x2 - x1
            time, voltage, actual_duration = self.pixels_to_signal(
                x_pix, y_pix, roi_height, roi_width,
                time_res, voltage_res)

            print(
                f"    Actual duration: {actual_duration:.3f}s, Voltage range: [{voltage.min():.2f}, {voltage.max():.2f}] mV\n")

            # Separate rhythm from regular leads
            if lead_name == 'Rhy':
                rhythm_signal = (time, voltage)
            else:
                regular_signals[lead_name] = (time, voltage)

        # Find shortest duration among regular leads
        min_duration = min(
            time.max() for time, voltage in regular_signals.values())
        min_points = min(
            len(time) for time, voltage in regular_signals.values())

        print(
            f"Regular leads - shortest duration: {min_duration:.3f}s with {min_points} points")

        # Create common time axis for regular leads
        common_time = np.linspace(0, min_duration, min_points)

        # Interpolate all regular leads to common time axis
        data = {'time': common_time}

        for lead_name, (time, voltage) in regular_signals.items():
            # Truncate to shortest duration
            mask = time <= min_duration
            time_truncated = time[mask]
            voltage_truncated = voltage[mask]

            # Interpolate to common time axis
            voltage_interp = np.interp(common_time, time_truncated,
                                       voltage_truncated)
            data[lead_name] = voltage_interp

        # Add rhythm strip separately if it exists
        if rhythm_signal is not None:
            rhy_time, rhy_voltage = rhythm_signal

            # Pad to match DataFrame length if needed
            if len(rhy_time) < len(common_time):
                rhy_time_padded = np.full(len(common_time), np.nan)
                rhy_voltage_padded = np.full(len(common_time), np.nan)
                rhy_time_padded[:len(rhy_time)] = rhy_time
                rhy_voltage_padded[:len(rhy_voltage)] = rhy_voltage
                data['Rhy_time'] = rhy_time_padded
                data['Rhy'] = rhy_voltage_padded
            else:
                # Truncate to match DataFrame length
                data['Rhy_time'] = rhy_time[:len(common_time)]
                data['Rhy'] = rhy_voltage[:len(common_time)]

        df = pd.DataFrame(data)
        return df


def process_directory(input_images_dir: str, input_labels_dir: str, output_dir: str):
    """
    Process all images and create CSV files for each sample.
    
    Args:
        input_images_dir: Directory containing images (e.g., 'data/binary')
        input_labels_dir: Directory containing label files (e.g., 'data/corrected_labels/labels')
        output_dir: Directory to save CSV files (e.g., 'data/digitize_leads')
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
    
    # Initialize digitizer
    digitizer = SimpleECGDigitizer(
        ecg_duration_sec=5.0,
        voltage_time_ratio=0.0025
    )
    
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
        print(f"{'-'*70}")
        
        try:
            # Digitize
            df = digitizer.digitize(
                image_path=str(img_path),
                labels_path=str(label_path)
            )
            
            # Save CSV file
            output_file = output_path / f"{img_path.stem}.csv"
            df.to_csv(output_file, index=False)
            
            processed_count += 1
            print(f"\n✓ Success!")
            print(f"✓ Saved: {output_file}")
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            
            # Get regular leads (exclude Rhy columns)
            if 'time' in df.columns:
                print(
                    f"  Regular leads duration: {df['time'].max():.3f} seconds")
                print(
                    f"  Regular leads sample rate: ~{len(df) / df['time'].max():.0f} Hz")
            
            if 'Rhy_time' in df.columns:
                rhy_time_valid = df['Rhy_time'].dropna()
                if len(rhy_time_valid) > 0:
                    print(
                        f"  Rhythm strip duration: {rhy_time_valid.max():.3f} seconds")
            
        except Exception as e:
            print(f"  ✗ Error processing {img_path.name}: {e}")
            import traceback
            traceback.print_exc()
            failed_count += 1
        
        print(f"{'-'*70}")
    
    print(f"\n{'='*70}")
    print(f"Processing complete!")
    print(f"  Successfully processed: {processed_count} images")
    print(f"  Failed: {failed_count} images")
    print(f"  CSV files saved to: {output_path}")
    print(f"{'='*70}")


# Usage
if __name__ == "__main__":
    # Get project root directory
    project_root = Path(__file__).parent.parent.parent
    
    # Process all images from data/binary and labels from data/corrected_labels/labels
    input_images_directory = str(project_root / 'data' / 'binary')
    input_labels_directory = str(project_root / 'data' / 'corrected_labels' / 'labels')
    output_directory = str(project_root / 'data' / 'digitize_leads')
    
    process_directory(input_images_directory, input_labels_directory, output_directory)
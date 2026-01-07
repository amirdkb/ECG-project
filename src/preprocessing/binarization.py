import cv2 as cv
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


class ECGPreprocessor:
    """
    Preprocessor to clean and binarize an ECG image.
    """

    def __init__(self, denoise_radius=4, max_group_size=2):
        """
        Initialization of the preprocessor.
        
        Args:
            denoise_radius (int): Radius for checking nearby labels in denoising (default: 5)
            max_group_size (int): Maximum size of groups to be removed if isolated (default: 3)
        """
        self.RADIUS = denoise_radius
        self.MAX_GROUP_SIZE = max_group_size

    def preprocess(self, image):
        """
        Preprocess an ECG image.

        Args:
            image (np.ndarray): ECG image as numpy array.

        Returns:
            np.ndarray: Processed and binarized image
        """
        ecg = image.copy()
        ecg_processed = self._gridline_removal(ecg)
        return ecg_processed

    def _gridline_removal(self, ecg):
        """
        Removes the gridline of an ECG image.
        
        Args:
            ecg (np.ndarray): ECG image.

        Returns:
            np.ndarray: Image binarized.
        """
        # Convert to HSV
        hsv_image = cv.cvtColor(ecg, cv.COLOR_BGR2HSV)
        
        # Define range for white/light colors
        lower = np.array([0, 0, 168])
        upper = np.array([255, 255, 255])
        mask = cv.inRange(hsv_image, lower, upper)
        
        # Convert to grayscale
        gray_image = cv.cvtColor(ecg, cv.COLOR_BGR2GRAY)
        
        # OTSU binarization
        threshold = self._binarize(mask)
        
        # Apply threshold
        _, binary = cv.threshold(mask, threshold, 255, cv.THRESH_BINARY)
        
        # Outline borders
        result = self._outline_borders(binary)
        
        # Apply denoising to remove single pixels and isolated small groups
        result = self._denoise(result)
        
        return result

    def _binarize(self, image):
        """
        Performs the Otsu's Thresholding algorithm to obtain a single intensity
        threshold that separate pixels into two classes, foreground and background.
        
        Args:
            image (np.ndarray): Grayscale image.

        Returns:
            int: Optimal threshold value.
        """
        L = 256
        height, width = image.shape
        N = height * width
        n, _ = np.histogram(image, L, range=(0, L - 1))
        p = n / N
        
        def omega(k):
            return sum(p[0:k])
        
        def mu(k):
            return sum([(i + 1) * p_i for i, p_i in enumerate(p[0:k])])
        
        mu_t = mu(L)
        
        def sigma_b(k):
            w = omega(k)
            if w == 0 or w == 1:
                return 0
            return ((mu_t * w - mu(k)) ** 2) / (w * (1 - w))
        
        # Calculate sigma_b for all k values
        sigma_b_vals = [sigma_b(k) for k in range(L)]
        
        # Get max sigma_b(k)
        k = max(enumerate(sigma_b_vals), key=lambda x: x[1])[0]
        
        return k

    def _outline_borders(self, image):
        """
        Outlines an ECG image, by joining all possible disconnected signals that have
        been cut off because they do not fit in the grid.

        Args:
            image (np.ndarray): ECG image.

        Returns:
            np.ndarray: ECG image outlined.
        """
        ecg = image.copy()
        WHITE = 255
        BLACK = 0
        height, width = ecg.shape
        MAX_DIST = int(0.02 * width)
        
        # Delete thick black lines in borders
        for row in list(range(10)) + list(range(height - 10, height)):
            points = np.where(ecg[row, :] == BLACK)[0]
            prop = np.count_nonzero(points) / width
            if prop >= 0.95:
                ecg[row, :] = WHITE
                
        for col in list(range(10)) + list(range(width - 10, width)):
            points = np.where(ecg[:, col] == BLACK)[0]
            prop = np.count_nonzero(points) / height
            if prop >= 0.95:
                ecg[:, col] = WHITE
                
        # Join possible disconnected signals due to space limitations
        non_white = np.any(ecg[:, :] == 0, axis=1)
        non_white_idx = np.where(non_white)[0]
        
        if len(non_white_idx) > 0:
            for row in [non_white_idx[0], non_white_idx[-1]]:
                points = np.where(ecg[row, :] == BLACK)[0]
                for p1, p2 in zip(points[0:], points[1:]):
                    if abs(p1 - p2) <= MAX_DIST:
                        ecg[row, p1:p2] = BLACK
                        
        return ecg

    def _denoise(self, binary):
        """
        Removes noise from binary image by:
        1. Removing all single pixels
        2. Removing small isolated groups that don't have nearby neighbors
        
        Args:
            binary (np.ndarray): Binary image (0 = black, 255 = white)
        
        Returns:
            np.ndarray: Denoised binary image
        """
        # Ensure binary
        _, binary_clean = cv.threshold(binary, 127, 255, cv.THRESH_BINARY)
        
        # -------------------------------
        # Stage 1: remove ALL single pixels (optimized)
        # -------------------------------
        num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
            255 - binary_clean, connectivity=8
        )
        
        # Vectorized removal of single pixels
        single_pixel_mask = np.zeros(num_labels, dtype=bool)
        single_pixel_mask[1:] = stats[1:, cv.CC_STAT_AREA] == 1  # skip background (label 0)
        
        # Create mask for all single pixel labels at once
        if np.any(single_pixel_mask):
            labels_to_remove = np.where(single_pixel_mask)[0]
            mask = np.isin(labels, labels_to_remove)
            cleaned = binary_clean.copy()
            cleaned[mask] = 255
        else:
            cleaned = binary_clean.copy()
        
        # -------------------------------
        # Stage 2: remove small isolated groups (optimized)
        # -------------------------------
        num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
            255 - cleaned, connectivity=8
        )
        
        h, w = cleaned.shape
        
        # Pre-filter labels by area to avoid unnecessary processing
        small_labels = []
        for label in range(1, num_labels):
            if stats[label, cv.CC_STAT_AREA] <= self.MAX_GROUP_SIZE:
                small_labels.append(label)
        
        if not small_labels:
            return cleaned
        
        # Use stats bounding boxes instead of np.where for better performance
        labels_to_remove = []
        
        for label in small_labels:
            # Get bounding box from stats (left, top, width, height)
            left = stats[label, cv.CC_STAT_LEFT]
            top = stats[label, cv.CC_STAT_TOP]
            width = stats[label, cv.CC_STAT_WIDTH]
            height = stats[label, cv.CC_STAT_HEIGHT]
            
            # Expand bounding box by RADIUS
            y1 = max(0, top - self.RADIUS)
            y2 = min(h, top + height + self.RADIUS)
            x1 = max(0, left - self.RADIUS)
            x2 = min(w, left + width + self.RADIUS)
            
            # Extract neighborhood
            neighborhood = labels[y1:y2, x1:x2]
            
            # Fast check: see if any non-zero, non-label pixels exist
            # This is faster than np.unique for small neighborhoods
            mask = (neighborhood != 0) & (neighborhood != label)
            if not np.any(mask):
                labels_to_remove.append(label)
        
        # Remove all isolated labels at once using vectorized operation
        if labels_to_remove:
            mask = np.isin(labels, labels_to_remove)
            cleaned[mask] = 255
        
        return cleaned


def process_ecg_image(image_path, output_dir=None, show_plot=False, keep_original_name=True):
    """
    Process a single ECG image, display and save results.
    
    Args:
        image_path (str): Path to the ECG image
        output_dir (str): Directory to save output (if None, saves in same dir as input)
        show_plot (bool): Whether to display plots (default: False)
        keep_original_name (bool): Whether to keep original filename (default: True)
    
    Returns:
        np.ndarray: Processed binary image
    """
    # Read image
    img = cv.imread(str(image_path))
    
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return None
    
    # Process
    preprocessor = ECGPreprocessor()
    processed = preprocessor.preprocess(img)
    
    # Prepare output path
    input_path = Path(image_path)
    if output_dir is None:
        output_dir = input_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Use original filename or add _binary suffix
    if keep_original_name:
        output_path = output_dir / input_path.name
    else:
        output_path = output_dir / f"{input_path.stem}_binary.png"
    
    # Save binary result
    cv.imwrite(str(output_path), processed)
    print(f"Saved binary image to: {output_path}")
    
    # Plot results if requested
    if show_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Original image
        axes[0].imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        axes[0].set_title(f'Original ECG Image\n{input_path.name}')
        axes[0].axis('off')
        
        # Processed image
        axes[1].imshow(processed, cmap='gray')
        axes[1].set_title('Processed & Binarized')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    return processed


def process_directory(directory_path, output_dir=None, show_plot=False, keep_original_name=True):
    """
    Process all ECG images in a directory.
    
    Args:
        directory_path (str): Path to directory containing ECG images
        output_dir (str): Directory to save outputs (if None, saves in input dir)
        show_plot (bool): Whether to display plots for each image (default: False)
        keep_original_name (bool): Whether to keep original filename (default: True)
    """
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"Error: Directory {directory_path} does not exist")
        return
    
    # Supported image formats
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    
    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(directory.glob(f'*{ext}'))
        image_files.extend(directory.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {directory_path}")
        return
    
    print(f"Found {len(image_files)} images in {directory_path}")
    print(f"{'='*60}")
    
    # Process each image
    results = []
    for img_path in image_files:
        print(f"\nProcessing: {img_path.name}")
        result = process_ecg_image(img_path, output_dir, show_plot=show_plot, keep_original_name=keep_original_name)
        if result is not None:
            results.append((img_path.name, result))
        print(f"{'-'*60}")
    
    print(f"\n{'='*60}")
    print(f"Processing complete! Processed {len(results)} images.")
    print(f"Binary images saved to: {output_dir if output_dir else directory}")


# Process all images from data/ecg_area and save to data/binary
if __name__ == "__main__":
    process_directory('data/ecg_area', output_dir='data/binary', show_plot=False, keep_original_name=True)



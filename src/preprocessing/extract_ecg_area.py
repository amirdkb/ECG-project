import os
import cv2

image_dir = "data/raw"
output_dir = "data/ecg_area"
CROP_RIGHT = 1450
CROP_LEFT = 200
CROP_TOP = 60
CROP_BOTTOM = 70

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(image_dir):
    image_path = os.path.join(image_dir, filename)

    img = cv2.imread(image_path)
    if img is None:
        continue  

    h, w, c = img.shape

    # Ensure width and height are large enough
    if w <= CROP_RIGHT + CROP_LEFT:
        print(f"Skipping {filename}: width ({w}) <= CROP_RIGHT + CROP_LEFT")
        continue
    if h <= CROP_TOP + CROP_BOTTOM:
        print(f"Skipping {filename}: height ({h}) <= CROP_TOP + CROP_BOTTOM")
        continue

    # Crop: top:bottom, left:right
    cropped_img = img[CROP_TOP:h - CROP_BOTTOM, CROP_LEFT:w - CROP_RIGHT, :]

    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, cropped_img)

    print(f"Cropped {filename}: new size = {cropped_img.shape}")

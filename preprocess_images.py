import os
from tqdm import tqdm
from preprocessing_utils import crop_and_enhance_file

# ---------------------------------------------------------------
# CLAHE PREPROCESSING FOR RETINAL IMAGES
#
# What CLAHE does:
# Regular retinal fundus images are often dark and low contrast.
# CLAHE (Contrast Limited Adaptive Histogram Equalization) works
# by dividing the image into small tiles and enhancing the contrast
# of each tile separately. This makes blood vessels, microaneurysms,
# hemorrhages and other DR indicators clearly visible to the model.
#
# This is the single most important step for retinal image analysis.
# Top Kaggle solutions all use some form of this preprocessing.
# ---------------------------------------------------------------

def process_split(split_name, image_size=260):
    """Process all images in a dataset split (train or val)."""
    base_dir = f"dataset/{split_name}"
    class_folders = os.listdir(base_dir)
    class_folders = [f for f in class_folders if os.path.isdir(os.path.join(base_dir, f))]

    total_processed = 0
    total_failed = 0

    for class_folder in sorted(class_folders):
        class_path = os.path.join(base_dir, class_folder)
        images = [f for f in os.listdir(class_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

        print(f"Processing {split_name}/{class_folder}: {len(images)} images")

        for image_file in tqdm(images, desc=class_folder):
            image_path = os.path.join(class_path, image_file)
            # Overwrite the original image with the enhanced version
            success = crop_and_enhance_file(image_path, image_path, image_size=image_size)
            if success:
                total_processed += 1
            else:
                total_failed += 1

    return total_processed, total_failed


print("Starting retinal image enhancement with CLAHE...")
print("This will overwrite original images with enhanced versions.")
print("This is a one-time operation.\n")

train_ok, train_fail = process_split("train", image_size=260)
print(f"\nTrain split: {train_ok} processed, {train_fail} failed")

val_ok, val_fail = process_split("val", image_size=260)
print(f"Val split:   {val_ok} processed, {val_fail} failed")

print("\nImage enhancement complete.")
print("Now run: python train_model.py")
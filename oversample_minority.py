import os
import cv2
import numpy as np
import random

# Target number of images per class after oversampling
# We bring all minority classes up to match the majority class
TARGET_PER_CLASS = 1400

CLASS_FOLDERS = {
    "0_No_DR":        1805,  # majority — do not touch
    "1_Mild":          370,  # undersample slightly
    "2_Moderate":      999,  # close to target
    "3_Severe":        193,  # needs most help
    "4_Proliferative": 295   # needs help
}

def augment_image(img):
    """Apply random augmentation to generate a new image variation."""
    # Random horizontal flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    # Random vertical flip
    if random.random() > 0.5:
        img = cv2.flip(img, 0)
    # Random rotation
    angle  = random.randint(0, 359)
    h, w   = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    img    = cv2.warpAffine(img, matrix, (w, h))
    # Random brightness
    factor     = random.uniform(0.8, 1.2)
    img        = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return img

train_dir = "dataset/train"

for class_folder, current_count in CLASS_FOLDERS.items():
    class_path = os.path.join(train_dir, class_folder)
    if not os.path.isdir(class_path):
        continue

    images = [f for f in os.listdir(class_path) if f.endswith('.png')]
    current = len(images)

    if current >= TARGET_PER_CLASS:
        print(f"{class_folder}: {current} images — no oversampling needed")
        continue

    needed = TARGET_PER_CLASS - current
    print(f"{class_folder}: {current} images — generating {needed} augmented copies")

    generated = 0
    while generated < needed:
        # Pick a random existing image to augment
        source_file = random.choice(images)
        source_path = os.path.join(class_path, source_file)
        img         = cv2.imread(source_path)
        if img is None:
            continue
        augmented     = augment_image(img)
        new_filename  = f"aug_{generated}_{source_file}"
        cv2.imwrite(os.path.join(class_path, new_filename), augmented)
        generated += 1

    print(f"{class_folder}: done — now has {TARGET_PER_CLASS} images")

print("\nOversampling complete. Now run train_model.py")
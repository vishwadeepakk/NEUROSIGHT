import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# The 5 DR severity classes from the APTOS dataset
# Folder names are prefixed with numbers so Keras loads them in order
CLASS_NAMES = {
    0: "0_No_DR",
    1: "1_Mild",
    2: "2_Moderate",
    3: "3_Severe",
    4: "4_Proliferative"
}

# Read the CSV file which contains image names and their labels
df = pd.read_csv("train.csv")
print(f"Total images found: {len(df)}")
print("\nClass distribution in dataset:")
print(df['diagnosis'].value_counts().sort_index())

# Recreate clean split folders each run so old files do not leak
for split in ["train", "val"]:
    split_dir = f"dataset/{split}"
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)
    for class_folder in CLASS_NAMES.values():
        os.makedirs(f"{split_dir}/{class_folder}", exist_ok=True)

# Split data: 80% for training, 20% for validation
# stratify=df['diagnosis'] ensures both splits have the same class proportions
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['diagnosis']
)

print(f"\nTraining set size:   {len(train_df)} images")
print(f"Validation set size: {len(val_df)} images")

def copy_images(dataframe, split_name):
    """Copy each image from train_images/ into its corresponding class subfolder."""
    success_count = 0
    missing_count = 0

    for _, row in dataframe.iterrows():
        image_filename = row['id_code'] + ".png"
        source_path = os.path.join("train_images", image_filename)
        destination_folder = f"dataset/{split_name}/{CLASS_NAMES[row['diagnosis']]}"
        destination_path = os.path.join(destination_folder, image_filename)

        if os.path.exists(source_path):
            shutil.copy2(source_path, destination_path)
            success_count += 1
        else:
            missing_count += 1

    print(f"{split_name}: Copied {success_count} images. Missing: {missing_count}")

print("\nOrganizing training images...")
copy_images(train_df, "train")

print("Organizing validation images...")
copy_images(val_df, "val")

print("\nDataset preparation is complete.")
print("You can now run train_model.py to start training the model.")
import os
import shutil
import random

# Path to your dataset (change this)
dataset_dir = r"D:\BrainTumorDataset"
train_dir = os.path.join(dataset_dir, "train")
val_dir = os.path.join(dataset_dir, "val")

# Create train/val folders
for folder in ["glioma", "meningioma", "pituitary", "notumor"]:
    os.makedirs(os.path.join(train_dir, folder), exist_ok=True)
    os.makedirs(os.path.join(val_dir, folder), exist_ok=True)

# Split ratio
split_ratio = 0.8  # 80% train, 20% validation

# Loop through classes
for folder in ["glioma", "meningioma", "pituitary", "notumor"]:
    folder_path = os.path.join(dataset_dir, folder)
    images = os.listdir(folder_path)
    random.shuffle(images)

    split_point = int(len(images) * split_ratio)
    train_images = images[:split_point]
    val_images = images[split_point:]

    for img in train_images:
        shutil.copy(os.path.join(folder_path, img), os.path.join(train_dir, folder, img))

    for img in val_images:
        shutil.copy(os.path.join(folder_path, img), os.path.join(val_dir, folder, img))

print("✅ Dataset split completed! Train and Validation sets created.")

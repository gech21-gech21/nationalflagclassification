"""
Script to split dataset into train/val/test folders (70/20/10)
"""
import os
import shutil
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Paths
DATA_DIR = Path(r"C:\Users\fikad\Documents\nationalflag\data\data")
OUTPUT_BASE = Path(r"C:\Users\fikad\Documents\nationalflag\split_data")
TRAIN_DIR = OUTPUT_BASE / "train"
VAL_DIR = OUTPUT_BASE / "val"
TEST_DIR = OUTPUT_BASE / "test"

# Create output directories
for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Split ratios
train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

# For each class
for class_name in os.listdir(DATA_DIR):
    class_path = DATA_DIR / class_name
    if not class_path.is_dir():
        continue
    images = [f for f in os.listdir(class_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    random.shuffle(images)
    n_total = len(images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train+n_val]
    test_imgs = images[n_train+n_val:]

    # Create class folders
    for split_dir, split_imgs in zip([TRAIN_DIR, VAL_DIR, TEST_DIR], [train_imgs, val_imgs, test_imgs]):
        split_class_dir = split_dir / class_name
        split_class_dir.mkdir(parents=True, exist_ok=True)
        for img in split_imgs:
            src = class_path / img
            dst = split_class_dir / img
            shutil.copy2(src, dst)

print("Dataset split complete! Results in:", OUTPUT_BASE)

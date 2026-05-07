import os
import random
from PIL import Image
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def augment_dataset(rotations=[90, 180, 270], random_rot_range=30):
    """
    Applies offline augmentation to all classes in the dataset using Pillow.
    For each image, it creates several rotated versions.
    """
    data_dir = config.DATA_DIR
    if not data_dir.exists():
        data_dir = Path(r"C:\Users\fikad\Documents\nationalflag\data\data")
    
    if not data_dir.exists():
        print(f"Error: Directory {data_dir} not found.")
        return

    print(f"--- Dataset Augmentation Tool (Pillow version) ---")
    print(f"Target: {data_dir}")
    print(f"Rotations to apply: {rotations} and random range +/-{random_rot_range}")
    
    total_original = 0
    total_augmented = 0
    classes_processed = 0
    
    # Iterate through each class folder
    for class_folder in sorted(os.listdir(data_dir)):
        class_path = data_dir / class_folder
        if not class_path.is_dir():
            continue
            
        # Get original images only
        try:
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        except Exception:
            continue
            
        original_images = [img for img in images if "_aug_" not in img]
        
        if not original_images:
            continue
            
        print(f"   Augmenting {class_folder} ({len(original_images)} images)...")
        classes_processed += 1
        total_original += len(original_images)
        
        for img_name in original_images:
            img_path = class_path / img_name
            try:
                with Image.open(img_path) as img:
                    # Convert to RGB if necessary (e.g. for PNG with alpha)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        
                    # 1. Apply fixed rotations
                    for angle in rotations:
                        if angle == 90:
                            aug_img = img.transpose(Image.ROTATE_90)
                        elif angle == 180:
                            aug_img = img.transpose(Image.ROTATE_180)
                        elif angle == 270:
                            aug_img = img.transpose(Image.ROTATE_270)
                        else:
                            aug_img = img.rotate(angle, expand=True)
                        
                        out_name = f"{Path(img_name).stem}_aug_rot{angle}.png"
                        aug_img.save(class_path / out_name)
                        total_augmented += 1
                    
                    # 2. Apply a random rotation
                    if random_rot_range > 0:
                        rand_angle = random.uniform(-random_rot_range, random_rot_range)
                        # expand=True keeps the whole rotated image but changes dimensions
                        aug_img = img.rotate(rand_angle, expand=True, resample=Image.BICUBIC)
                        out_name = f"{Path(img_name).stem}_aug_rand{int(rand_angle)}.png"
                        aug_img.save(class_path / out_name)
                        total_augmented += 1
            except Exception as e:
                print(f"      [Error] Failed to process {img_name}: {e}")

    print(f"\n--- Augmentation Summary ---")
    print(f"Classes Processed:  {classes_processed}")
    print(f"Original Images:   {total_original}")
    print(f"Augmented Images:  {total_augmented}")
    print(f"Total New Dataset: {total_original + total_augmented}")
    print(f"-----------------------------")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Augment dataset with rotations")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()
    
    if args.yes:
        augment_dataset()
    else:
        confirm = input("This will permanently ADD augmented images to your data folder. Continue? (y/n): ")
        if confirm.lower() == 'y':
            augment_dataset()
        else:
            print("Operation cancelled.")

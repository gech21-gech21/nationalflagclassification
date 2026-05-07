import os
import shutil
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def prepare_binary_dataset():
    """Create a binary dataset (flag vs not_flag) for Model 1"""
    raw_data_dir = config.DATA_DIR
    binary_dir = config.BINARY_DATA_DIR
    
    flag_out = binary_dir / "data"
    not_flag_out = binary_dir / "not_flag"
    
    # Create output dirs
    flag_out.mkdir(parents=True, exist_ok=True)
    not_flag_out.mkdir(parents=True, exist_ok=True)
    
    print(f"Preparing binary dataset in {binary_dir}...")
    
    # Process all folders in raw_data_dir
    for class_folder in os.listdir(raw_data_dir):
        class_path = raw_data_dir / class_folder
        if not class_path.is_dir():
            continue
            
        if class_folder.lower() == 'not_flag':
            # Copy to not_flag
            print(f"   Moving images from {class_folder} to 'not_flag'...")
            for img in os.listdir(class_path):
                if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                    shutil.copy2(class_path / img, not_flag_out / f"notflag_{img}")
        else:
            # Copy to flag
            print(f"   Moving images from {class_folder} to 'flag'...")
            for img in os.listdir(class_path):
                if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                    shutil.copy2(class_path / img, flag_out / f"{class_folder}_{img}")
    
    print("\nBinary dataset preparation complete!")
    print(f"   - Flags: {len(os.listdir(flag_out))} images")
    print(f"   - Not Flags: {len(os.listdir(not_flag_out))} images")

if __name__ == "__main__":
    prepare_binary_dataset()

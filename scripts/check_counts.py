import os
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def count_images():
    data_dir = config.DATA_DIR
    if not data_dir.exists():
        data_dir = Path(r"C:\Users\fikad\Documents\nationalflag\data\data")
    
    if not data_dir.exists():
        print(f"Error: Directory {data_dir} not found.")
        return

    print(f"{'Class/Country':<30} | {'Image Count':<12}")
    print("-" * 45)
    
    total_images = 0
    class_counts = []
    
    for class_folder in sorted(os.listdir(data_dir)):
        class_path = data_dir / class_folder
        if class_path.is_dir():
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
            count = len(images)
            class_counts.append((class_folder, count))
            total_images += count
            print(f"{class_folder:<30} | {count:<12}")

    print("-" * 45)
    print(f"{'TOTAL':<30} | {total_images:<12}")

if __name__ == "__main__":
    count_images()

import os
import random
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def delete_half_images():
    """
    Randomly deletes 50% of images from each class folder in the data directory.
    This helps in reducing the dataset size for faster training while maintaining class balance.
    """
    data_dir = config.DATA_DIR
    
    if not data_dir.exists():
        print(f"Error: Data directory {data_dir} does not exist.")
        # Try fallback to absolute path if config path is relative and failing
        data_dir = Path(r"C:\Users\fikad\Documents\nationalflag\data\data")
        if not data_dir.exists():
            print("Fallback path also failed.")
            return

    print(f"--- Dataset Reduction Tool ---")
    print(f"Target Directory: {data_dir}")
    print(f"Action: Randomly delete 50% of images from each class folder.")
    
    total_deleted = 0
    total_kept = 0
    folders_processed = 0
    
    # Iterate through each class folder
    for class_folder in os.listdir(data_dir):
        class_path = data_dir / class_folder
        if not class_path.is_dir():
            continue
            
        # List all images
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        if not images:
            continue
            
        # Shuffle to pick randomly
        random.shuffle(images)
        
        # Calculate how many to delete (50%)
        num_to_delete = len(images) // 2
        
        if num_to_delete == 0 and len(images) > 1:
            # Ensure at least one is deleted if there are at least 2 images and we want to be strict? 
            # Actually // 2 is fine. If 1 image, 0 deleted. If 2 images, 1 deleted.
            pass
            
        # Images to delete
        to_delete = images[:num_to_delete]
        
        # Delete them
        for img_name in to_delete:
            img_path = class_path / img_name
            try:
                os.remove(img_path)
                total_deleted += 1
            except Exception as e:
                print(f"   [Error] Could not delete {img_name}: {e}")
        
        kept_count = len(images) - len(to_delete)
        total_kept += kept_count
        folders_processed += 1
        
        # Optional: print progress for every 10 folders to avoid spamming if there are many
        if folders_processed % 20 == 0:
            print(f"   Processed {folders_processed} classes...")

    print(f"\n--- Reduction Summary ---")
    print(f"Total Classes Processed: {folders_processed}")
    print(f"Total Images Deleted:    {total_deleted}")
    print(f"Total Images Remaining:  {total_kept}")
    print(f"--------------------------")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reduce dataset by 50%")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()
    
    if args.yes:
        delete_half_images()
    else:
        confirm = input("This will PERMANENTLY delete 50% of images in your data folder. Continue? (y/n): ")
        if confirm.lower() == 'y':
            delete_half_images()
        else:
            print("Operation cancelled.")

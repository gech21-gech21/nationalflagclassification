# filepath: data_preprocessing.py
"""
Data Preprocessing Module for National Flag Identification
Handles data loading, augmentation, and batch generation
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import config
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class FlagDataGenerator:
    """Data generator for national flag images"""
    
    def __init__(self, data_dir=None, img_size=(224, 224), batch_size=32):
        """
        Initialize the data generator
        
        Args:
            data_dir: Path to the dataset directory
            img_size: Tuple of (height, width) for resizing images
            batch_size: Batch size for training
        """
        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = []
        self.num_classes = 0
        
    def load_dataset_info(self):
        """Load dataset information and create class mappings"""
        print("[INFO] Loading dataset information...")
        
        # Get all class directories
        class_dirs = sorted([d for d in os.listdir(self.data_dir) 
                           if os.path.isdir(self.data_dir / d)])
        
        self.class_names = class_dirs
        self.num_classes = len(class_dirs)
        
        # Create class to index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        # Count total images
        total_images = 0
        image_paths = []
        labels = []
        
        for class_name in class_dirs:
            class_path = self.data_dir / class_name
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_name in images:
                image_paths.append(str(class_path / img_name))
                labels.append(class_name)
            
            total_images += len(images)
        
        print(f"   [OK] Found {self.num_classes} classes")
        print(f"   [OK] Total images: {total_images}")
        
        return image_paths, labels
    
    def create_train_val_split(self, image_paths, labels, val_split=0.2, random_seed=42):
        """Split data into training and validation sets"""
        print(f"\n[INFO] Splitting data ({int(val_split*100)}% validation)...")
        
        X_train, X_val, y_train, y_val = train_test_split(
            image_paths, labels,
            test_size=val_split,
            random_state=random_seed,
            stratify=labels
        )
        
        print(f"   [OK] Training samples: {len(X_train)}")
        print(f"   [OK] Validation samples: {len(X_val)}")
        
        return X_train, X_val, y_train, y_val
    
    def create_data_generators(self, X_train, y_train, X_val, y_val):
        """Create Keras data generators with augmentation"""
        print("\n[INFO] Creating data generators...")
        
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=config.DATA_AUGMENTATION["rotation_range"],
            width_shift_range=config.DATA_AUGMENTATION["width_shift_range"],
            height_shift_range=config.DATA_AUGMENTATION["height_shift_range"],
            shear_range=config.DATA_AUGMENTATION["shear_range"],
            zoom_range=config.DATA_AUGMENTATION["zoom_range"],
            horizontal_flip=config.DATA_AUGMENTATION["horizontal_flip"],
            fill_mode=config.DATA_AUGMENTATION["fill_mode"]
        )
        
        # Validation data generator (no augmentation)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_dataframe(
            dataframe=pd.DataFrame({'filename': X_train, 'class': y_train}),
            x_col='filename',
            y_col='class',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=config.RANDOM_SEED
        )
        
        val_generator = val_datagen.flow_from_dataframe(
            dataframe=pd.DataFrame({'filename': X_val, 'class': y_val}),
            x_col='filename',
            y_col='class',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=config.RANDOM_SEED
        )
        
        print(f"   [OK] Train generator: {train_generator.samples} samples")
        print(f"   [OK] Val generator: {val_generator.samples} samples")
        
        return train_generator, val_generator
    
    def load_image(self, image_path, target_size=(224, 224)):
        """Load and preprocess a single image"""
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize(target_size)
            img_array = np.array(img) / 255.0
            return img_array
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def prepare_full_dataset(self):
        """Prepare the complete dataset"""
        # Load dataset info
        image_paths, labels = self.load_dataset_info()
        
        # Split into train/val
        X_train, X_val, y_train, y_val = self.create_train_val_split(
            image_paths, labels, 
            val_split=config.VALIDATION_SPLIT,
            random_seed=config.RANDOM_SEED
        )
        
        # Create generators
        train_gen, val_gen = self.create_data_generators(X_train, y_train, X_val, y_val)
        
        return train_gen, val_gen
    
    def get_class_label(self, index):
        """Get class name from index"""
        return self.idx_to_class.get(index, "Unknown")


def load_data():
    """Main function to load and prepare data"""
    print("=" * 60)
    print("NATIONAL FLAG IDENTIFICATION - DATA LOADING")
    print("=" * 60)
    
    # Initialize data generator
    data_gen = FlagDataGenerator(
        data_dir=config.DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE
    )
    
    # Prepare dataset
    train_generator, val_generator = data_gen.prepare_full_dataset()
    
    print("\n[OK] Data loading complete!")
    print(f"   Number of classes: {data_gen.num_classes}")
    print(f"   Image size: {config.IMG_SIZE}")
    print(f"   Batch size: {config.BATCH_SIZE}")
    
    return train_generator, val_generator, data_gen


if __name__ == "__main__":
    # Test data loading
    train_gen, val_gen, data_gen = load_data()
    print(f"\nClass mapping: {data_gen.class_to_idx}")
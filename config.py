# filepath: config.py
"""
Configuration settings for National Flag Identification Project
"""

import os
from pathlib import Path

# ============== PATHS ==============
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "data"
SPLIT_DATA_BASE = BASE_DIR / "split_data"
TRAIN_DIR = SPLIT_DATA_BASE / "train"
VAL_DIR = SPLIT_DATA_BASE / "val"
TEST_DIR = SPLIT_DATA_BASE / "test"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "output"
BINARY_DATA_DIR = BASE_DIR / "data" / "binary"

# Create directories
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ============== DATA CONFIGURATION ==============
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42

# ============== TRAINING CONFIGURATION ==============
VALIDATION_SPLIT = 0.2
EPOCHS = 10
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-7

# ============== MODEL CONFIGURATION ==============
def get_num_classes():
    if os.path.exists(TRAIN_DIR):
        return len([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(TRAIN_DIR / d)])
    return 195 # Fallback

NUM_CLASSES = get_num_classes()
USE_TRANSFER_LEARNING = True
BASE_MODEL = "MobileNetV2"
CONFIDENCE_THRESHOLD = 0.7  # Increased to 0.7 as per requirements
LOW_CONFIDENCE_MSG = "this image not flag"

# ============== AUGMENTATION ==============
DATA_AUGMENTATION = {
    "rotation_range": 30,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.2,
    "zoom_range": 0.3,
    "brightness_range": [0.8, 1.2],
    "horizontal_flip": True,
    "fill_mode": "nearest"
}

# ============== MODEL PATHS ==============
BEST_MODEL_PATH = MODEL_DIR / "best_flag_model.h5"
FINAL_MODEL_PATH = MODEL_DIR / "final_flag_model.h5"
DETECTOR_MODEL_PATH = MODEL_DIR / "detector.h5"
CLASSIFIER_MODEL_PATH = MODEL_DIR / "classifier.h5"

# ============== MESSAGES ==============
NOT_A_FLAG_MSG = "not flag"
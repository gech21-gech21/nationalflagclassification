import os
import sys
import tensorflow as tf
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import data_preprocessing
import model as model_module

def train_detector():
    print("=" * 70)
    print("STAGE 1: TRAINING FLAG DETECTOR (Binary)")
    print("=" * 70)
    
    # Initialize data generator for BINARY data
    data_gen = data_preprocessing.FlagDataGenerator(
        data_dir=config.BINARY_DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE
    )
    
    # Prepare dataset
    train_generator, val_generator = data_gen.prepare_full_dataset()
    
    # Create model (2 classes: flag, not_flag)
    model = model_module.get_model('transfer', num_classes=2)
    model = model_module.compile_model(model, learning_rate=config.LEARNING_RATE)
    
    # Get callbacks
    callbacks = model_module.get_callbacks(config.DETECTOR_MODEL_PATH)
    
    # Train
    print("\nTraining Stage 1...")
    history = model.fit(
        train_generator,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\nDetector model saved to: {config.DETECTOR_MODEL_PATH}")
    return model, history

if __name__ == "__main__":
    train_detector()

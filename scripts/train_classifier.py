import os
import sys
import tensorflow as tf
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import data_preprocessing
import model as model_module

def train_classifier():
    print("=" * 70)
    print("STAGE 2: TRAINING COUNTRY CLASSIFIER (Multi-class)")
    print("=" * 70)
    
    # Initialize data generator for MULTI-CLASS data (excluding not_flag)
    # We will use the original DATA_DIR but filter out not_flag folder
    data_gen = data_preprocessing.FlagDataGenerator(
        data_dir=config.DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE
    )
    
    # Load info and filter out 'not_flag'
    image_paths, labels = data_gen.load_dataset_info()
    
    # Filter
    filtered_data = [(p, l) for p, l in zip(image_paths, labels) if l.lower() != 'not_flag']
    X = [d[0] for d in filtered_data]
    y = [d[1] for d in filtered_data]
    
    # Split
    X_train, X_val, y_train, y_val = data_gen.create_train_val_split(X, y)
    
    # Create generators
    train_generator, val_generator = data_gen.create_data_generators(X_train, y_train, X_val, y_val)
    
    # Create model
    num_countries = len(set(y))
    model = model_module.get_model('transfer', num_classes=num_countries)
    model = model_module.compile_model(model, learning_rate=config.LEARNING_RATE)
    
    # Get callbacks
    callbacks = model_module.get_callbacks(config.CLASSIFIER_MODEL_PATH)
    
    # Train
    print("\nTraining Stage 2...")
    history = model.fit(
        train_generator,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\nClassifier model saved to: {config.CLASSIFIER_MODEL_PATH}")
    return model, history

if __name__ == "__main__":
    train_classifier()

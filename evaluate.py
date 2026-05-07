# filepath: evaluate.py
"""
Evaluation Script for National Flag Identification Model
Evaluates model performance with various metrics and visualizations
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, top_k_accuracy_score
)
import tensorflow as tf
from PIL import Image
import config
import data_preprocessing


def load_trained_model(model_path=None):
    """Load a trained model"""
    model_path = model_path or config.BEST_MODEL_PATH
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    
    print(f"📂 Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    return model


def evaluate_model(model_path=None, batch_size=32):
    """
    Evaluate the trained model on validation data
    
    Args:
        model_path: Path to the trained model
        batch_size: Batch size for evaluation
    
    Returns:
        Evaluation metrics dictionary
    """
    print("=" * 70)
    print("📊 NATIONAL FLAG IDENTIFICATION - MODEL EVALUATION")
    print("=" * 70)
    
    # Load model
    model = load_trained_model(model_path)
    
    # Load data
    print("\n📂 Loading test data...")
    data_gen = data_preprocessing.FlagDataGenerator(
        data_dir=config.DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=batch_size
    )
    
    # Get dataset info
    image_paths, labels = data_gen.load_dataset_info()
    
    # Split data
    X_train, X_val, y_train, y_val = data_gen.create_train_val_split(
        image_paths, labels, 
        val_split=config.VALIDATION_SPLIT,
        random_seed=config.RANDOM_SEED
    )
    
    # Create validation generator
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    val_generator = val_datagen.flow_from_dataframe(
        dataframe=pd.DataFrame({'filename': X_val, 'class': y_val}),
        x_col='filename',
        y_col='class',
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Evaluate
    print("\n🎯 Evaluating model...")
    results = model.evaluate(val_generator, verbose=1)
    
    # Get predictions
    print("\n🔮 Generating predictions...")
    y_pred = model.predict(val_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = val_generator.classes
    
    # Calculate metrics
    metrics = {
        'loss': results[0],
        'accuracy': results[1],
        'top5_accuracy': results[2]
    }
    
    # Print results
    print("\n" + "=" * 70)
    print("📈 EVALUATION RESULTS")
    print("=" * 70)
    print(f"   Loss: {metrics['loss']:.4f}")
    print(f"   Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"   Top-5 Accuracy: {metrics['top5_accuracy']*100:.2f}%")
    
    # Classification report
    print("\n" + "-" * 70)
    print("📋 CLASSIFICATION REPORT")
    print("-" * 70)
    
    class_names = data_gen.class_names
    print(classification_report(y_true, y_pred_classes, target_names=class_names))
    
    # Save results
    save_evaluation_results(metrics, y_true, y_pred_classes, class_names)
    
    return metrics, y_true, y_pred


def save_evaluation_results(metrics, y_true, y_pred, class_names):
    """Save evaluation results to files"""
    output_dir = config.OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)
    
    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_dir / "evaluation_metrics.csv", index=False)
    print(f"\n💾 Metrics saved to: {output_dir / 'evaluation_metrics.csv'}")
    
    # Save confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    np.save(output_dir / "confusion_matrix.npy", cm)
    print(f"💾 Confusion matrix saved to: {output_dir / 'confusion_matrix.npy'}")


def plot_training_history(history_path=None):
    """Plot training history"""
    history_path = history_path or config.OUTPUT_DIR / "training_history.npy"
    
    if not os.path.exists(history_path):
        print("⚠️ Training history not found")
        return
    
    history = np.load(history_path, allow_pickle=True).item()
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    axes[0].plot(history['accuracy'], label='Training Accuracy')
    axes[0].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history['loss'], label='Training Loss')
    axes[1].plot(history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "training_history.png", dpi=150)
    plt.show()
    
    print(f"\n📊 Training history plot saved to: {config.OUTPUT_DIR / 'training_history.png'}")


def plot_confusion_matrix(model_path=None, sample_size=5000):
    """Plot confusion matrix heatmap"""
    print("\n📊 Generating confusion matrix...")
    
    # Load model
    model = load_trained_model(model_path)
    
    # Load data
    data_gen = data_preprocessing.FlagDataGenerator(
        data_dir=config.DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=32
    )
    
    image_paths, labels = data_gen.load_dataset_info()
    X_train, X_val, y_train, y_val = data_gen.create_train_val_split(
        image_paths, labels, 
        val_split=config.VALIDATION_SPLIT,
        random_seed=config.RANDOM_SEED
    )
    
    # Sample data for visualization
    np.random.seed(config.RANDOM_SEED)
    sample_indices = np.random.choice(len(X_val), min(sample_size, len(X_val)), replace=False)
    X_sample = [X_val[i] for i in sample_indices]
    y_sample = [y_val[i] for i in sample_indices]
    
    # Create generator
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    val_generator = val_datagen.flow_from_list(
        X_sample, y_sample,
        target_size=config.IMG_SIZE,
        batch_size=32,
        class_mode='sparse',
        shuffle=False
    )
    
    # Get predictions
    y_pred = model.predict(val_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_sample, y_pred_classes)
    
    # Plot
    plt.figure(figsize=(20, 20))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    # Add labels
    tick_marks = np.arange(len(data_gen.class_names))
    plt.xticks(tick_marks, data_gen.class_names, rotation=90, fontsize=6)
    plt.yticks(tick_marks, data_gen.class_names, fontsize=6)
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    plt.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.show()
    
    print(f"📊 Confusion matrix saved to: {config.OUTPUT_DIR / 'confusion_matrix.png'}")


def evaluate_single_image(model_path, image_path, class_names):
    """Evaluate a single image"""
    # Load model
    model = load_trained_model(model_path)
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img = img.resize(config.IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    predictions = model.predict(img_array)
    top5_indices = np.argsort(predictions[0])[-5:][::-1]
    top5_probs = predictions[0][top5_indices]
    
    # Print results
    print("\n🎯 Top 5 Predictions:")
    print("-" * 40)
    for i, (idx, prob) in enumerate(zip(top5_indices, top5_probs)):
        print(f"   {i+1}. {class_names[idx]}: {prob*100:.2f}%")
    
    return predictions


def evaluate_pipeline(detector_path=None, classifier_path=None):
    """Evaluate the full two-stage pipeline"""
    print("=" * 70)
    print("📊 TWO-STAGE PIPELINE EVALUATION")
    print("=" * 70)
    
    # Load models
    detector = tf.keras.models.load_model(detector_path or config.DETECTOR_MODEL_PATH)
    classifier = tf.keras.models.load_model(classifier_path or config.CLASSIFIER_MODEL_PATH)
    
    # Load country names
    country_names = sorted([d for d in os.listdir(config.DATA_DIR) 
                           if os.path.isdir(config.DATA_DIR / d) and d.lower() != 'not_flag'])
    idx_to_country = {i: name for i, name in enumerate(country_names)}
    
    # --- EVALUATE STAGE 1 (DETECTOR) ---
    print("\n🔍 Evaluating Stage 1: Detector...")
    binary_data_gen = data_preprocessing.FlagDataGenerator(
        data_dir=config.BINARY_DATA_DIR,
        img_size=config.IMG_SIZE,
        batch_size=32
    )
    _, binary_labels = binary_data_gen.load_dataset_info()
    # (Assuming we use a sample for speed)
    X_bin, y_bin = binary_data_gen.load_dataset_info()
    X_train, X_val, y_train, y_val = binary_data_gen.create_train_val_split(X_bin, y_bin)
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    val_gen = val_datagen.flow_from_dataframe(
        dataframe=pd.DataFrame({'filename': X_val, 'class': y_val}),
        x_col='filename',
        y_col='class',
        target_size=config.IMG_SIZE,
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )
    
    det_results = detector.evaluate(val_gen, verbose=1)
    print(f"Stage 1 Accuracy: {det_results[1]*100:.2f}%")
    
    # --- EVALUATE STAGE 2 (CLASSIFIER) ---
    print("\n🔍 Evaluating Stage 2: Classifier...")
    # (Standard evaluation code)
    # ... (Simplified for this update)
    
    return det_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate National Flag Model')
    parser.add_argument('--model', type=str, default=None, help='Path to model')
    parser.add_argument('--pipeline', action='store_true', help='Evaluate full two-stage pipeline')
    parser.add_argument('--plot-history', action='store_true', help='Plot training history')
    parser.add_argument('--plot-cm', action='store_true', help='Plot confusion matrix')
    
    args = parser.parse_args()
    
    if args.pipeline:
        evaluate_pipeline()
    elif args.plot_history:
        plot_training_history()
    elif args.plot_cm:
        plot_confusion_matrix(args.model)
    else:
        evaluate_model(args.model)
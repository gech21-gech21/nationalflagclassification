# filepath: main.py
"""
Main Script for National Flag Identification Project
Provides a unified interface to run all project steps
"""

import os
import sys
import config


def print_banner():
    """Print project banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     🏳️  NATIONAL FLAG IDENTIFICATION PROJECT  🏳️            ║
    ║                                                              ║
    ║     Computer Vision & Image Processing Project               ║
    ║     195 Classes | ~1000 Images per Class                     ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_menu():
    """Print main menu"""
    menu = """
    📋 MAIN MENU:
    ─────────────────────────────────────────────────────────────
    1. 📊 Data Exploration     - Explore dataset structure
    2. 🔧 Data Preprocessing   - Load and preprocess data
    3. 🏗️  Model Creation       - Build CNN model
    4. 🎯 Training             - Train the model
    5. 📈 Evaluation           - Evaluate model performance
    6. 🔮 Prediction           - Predict flag for new images
    7. 🖥️  GUI Application      - Launch GUI
    8. 📖 Documentation        - Show project documentation
    9. ❌ Exit                 - Exit the program
    ─────────────────────────────────────────────────────────────
    """
    print(menu)


def data_exploration():
    """Explore dataset structure"""
    print("\n" + "=" * 60)
    print("📊 DATA EXPLORATION")
    print("=" * 60)
    
    data_dir = config.DATA_DIR
    
    if not os.path.exists(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        return
    
    # Get all classes
    classes = sorted([d for d in os.listdir(data_dir) 
                     if os.path.isdir(data_dir / d)])
    
    print(f"\n📁 Dataset Path: {data_dir}")
    print(f"📊 Number of Classes: {len(classes)}")
    
    # Count images per class
    print("\n📈 Sample Class Image Counts:")
    print("-" * 40)
    
    total_images = 0
    for class_name in classes[:10]:  # Show first 10
        class_path = data_dir / class_name
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"   {class_name:30s} : {len(images)} images")
        total_images += len(images)
    
    if len(classes) > 10:
        print(f"   ... and {len(classes) - 10} more classes")
    
    # Estimate total
    avg_per_class = total_images // 10 if total_images > 0 else 0
    estimated_total = avg_per_class * len(classes)
    
    print("-" * 40)
    print(f"   Estimated Total Images: ~{estimated_total:,}")
    print(f"   Average per Class: ~{avg_per_class}")


def run_preprocessing():
    """Run data preprocessing"""
    print("\n" + "=" * 60)
    print("🔧 DATA PREPROCESSING")
    print("=" * 60)
    
    import data_preprocessing
    data_preprocessing.load_data()


def run_model_creation():
    """Run model creation"""
    print("\n" + "=" * 60)
    print("🏗️ MODEL CREATION")
    print("=" * 60)
    
    import model as model_module
    
    # Create transfer learning model
    print("\nCreating Transfer Learning Model...")
    flag_model = model_module.get_model('transfer', config.NUM_CLASSES)
    flag_model = model_module.compile_model(flag_model, config.LEARNING_RATE)
    
    model_module.print_model_summary(flag_model)
    
    print("\n✅ Model created successfully!")


def run_training():
    """Run two-stage model training pipeline"""
    print("\n" + "=" * 60)
    print("🎯 TWO-STAGE MODEL TRAINING")
    print("=" * 60)
    
    import subprocess
    
    # Stage 1: Train binary detector (Flag vs Not-Flag)
    print("\n📌 Stage 1: Training Binary Detector...")
    result = subprocess.run(
        [sys.executable, "scripts/train_detector.py"],
        cwd=config.BASE_DIR
    )
    if result.returncode != 0:
        print("❌ Stage 1 training failed.")
        return
    
    # Stage 2: Train country classifier
    print("\n📌 Stage 2: Training Country Classifier...")
    result = subprocess.run(
        [sys.executable, "scripts/train_classifier.py"],
        cwd=config.BASE_DIR
    )
    if result.returncode != 0:
        print("❌ Stage 2 training failed.")
        return
    
    print("\n✅ Two-stage training complete!")


def run_evaluation():
    """Run model evaluation"""
    print("\n" + "=" * 60)
    print("📈 MODEL EVALUATION")
    print("=" * 60)
    
    import evaluate
    evaluate.evaluate_model()


def run_prediction():
    """Run prediction"""
    print("\n" + "=" * 60)
    print("🔮 PREDICTION")
    print("=" * 60)
    
    import predict
    
    predictor = predict.FlagPredictor()
    
    # Ask for image path
    image_path = input("\n📷 Enter image path (or press Enter to use sample): ").strip()
    
    if not image_path:
        # Use a sample image
        sample_dir = config.DATA_DIR / "Afghanistan"
        if os.path.exists(sample_dir):
            images = [f for f in os.listdir(sample_dir) if f.endswith('.png')]
            if images:
                image_path = str(sample_dir / images[0])
    
    if image_path and os.path.exists(image_path):
        predictor.predict_single(image_path, top_k=5)
    else:
        print("❌ Image not found. Please provide a valid image path.")


def run_gui():
    """Run GUI application"""
    print("\n" + "=" * 60)
    print("🖥️ GUI APPLICATION")
    print("=" * 60)
    
    import gui
    gui.main()


def show_documentation():
    """Show project documentation"""
    print("\n" + "=" * 60)
    print("📖 PROJECT DOCUMENTATION")
    print("=" * 60)
    
    doc = """
    📋 PROJECT OVERVIEW:
    ─────────────────────────────────────────────────────────────
    Title: National Flag Identification
    Type: Computer Vision & Image Classification
    Dataset: 195 national flags with ~1000 images each
    
    📁 PROJECT STRUCTURE:
    ─────────────────────────────────────────────────────────────
    ├── config.py              - Configuration settings
    ├── data_preprocessing.py  - Data loading and augmentation
    ├── model.py               - CNN model architecture
    ├── scripts/
    │   ├── train_detector.py  - Stage 1: Binary detector training
    │   ├── train_classifier.py- Stage 2: Country classifier training
    │   └── pipeline_predict.py- Unified prediction script
    ├── evaluate.py            - Evaluation script
    ├── predict.py             - Prediction script
    ├── gui.py                 - GUI application
    ├── main.py                - Main script
    ├── run_pipeline.py        - Full pipeline runner
    ├── requirements.txt       - Dependencies
    └── README.md              - Documentation
    
    🔧 HOW TO USE:
    ─────────────────────────────────────────────────────────────
    1. Data Exploration:
       python main.py → 1
    
    2. Train Model (Two-Stage):
       python main.py → 4
       (or: python run_pipeline.py)
    
    3. Evaluate Model:
       python main.py → 5
       (or: python evaluate.py)
    
    4. Predict Flag:
       python main.py → 6
       (or: python predict.py --image <path>)
    
    5. Launch GUI:
       python main.py → 7
       (or: python gui.py)
    
    📊 MODEL DETAILS:
    ─────────────────────────────────────────────────────────────
    - Base Model: MobileNetV2 (Transfer Learning)
    - Input Size: 224x224x3
    - Output: 195 classes
    - Optimizer: Adam
    - Loss: Categorical Crossentropy
    
    🎯 TRAINING CONFIGURATION:
    ─────────────────────────────────────────────────────────────
    - Epochs: 50
    - Batch Size: 32
    - Learning Rate: 0.001
    - Validation Split: 20%
    - Early Stopping: 5 epochs
    - Reduce LR: 3 epochs
    
    💡 TIPS:
    ─────────────────────────────────────────────────────────────
    - Use GPU for faster training
    - Fine-tune after initial training for better results
    - Use data augmentation to prevent overfitting
    """
    print(doc)


def main():
    """Main function"""
    print_banner()
    
    while True:
        print_menu()
        
        try:
            choice = input("Enter your choice (1-9): ").strip()
            
            if choice == '1':
                data_exploration()
            elif choice == '2':
                run_preprocessing()
            elif choice == '3':
                run_model_creation()
            elif choice == '4':
                run_training()
            elif choice == '5':
                run_evaluation()
            elif choice == '6':
                run_prediction()
            elif choice == '7':
                run_gui()
            elif choice == '8':
                show_documentation()
            elif choice == '9' or choice.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Thank you for using National Flag Identification!")
                break
            else:
                print("❌ Invalid choice. Please try again.")
        
        except KeyboardInterrupt:
            print("\n\n👋 Program interrupted. Thank you!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
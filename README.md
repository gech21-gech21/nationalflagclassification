# National Flag Identification Project

## Project Overview
- **Project Title**: National Flag Identification (Two-Stage Pipeline)
- **Dataset**: 195 flag classes + 1 noise class ('not_flag')
- **Stage 1**: Binary Detector (Flag vs. Not-Flag)
- **Stage 2**: Multi-class Classifier (Country Labels)

## Project Structure
```
nationalflag/
├── config.py              # Configuration settings
├── data_preprocessing.py  # Data loading and augmentation
├── model.py               # CNN model architecture
├── run_pipeline.py        # Master script to run all stages
├── scripts/
│   ├── prepare_data.py    # Prepares binary dataset
│   ├── train_detector.py  # Trains Stage 1 model
│   ├── train_classifier.py # Trains Stage 2 model
│   └── pipeline_predict.py # Unified prediction script
├── gui.py                 # GUI application
├── requirements.txt       # Dependencies
└── README.md              # Project documentation
```

## Model Architecture
- **Base Model**: Custom CNN with transfer learning (MobileNetV2/EfficientNet)
- **Input Size**: 224x224x3
- **Output**: 195 classes (national flags)

## Training Configuration
- **Epochs**: 10
- **Batch Size**: 32
- **Optimizer**: Adam
- **Learning Rate**: 0.001
- **Validation Split**: 20%

## Dependencies
- TensorFlow >= 2.10.0
- Keras >= 2.12.0
- OpenCV >= 4.7.0
- NumPy >= 1.23.0
- Matplotlib >= 3.7.0
- Pandas >= 2.0.0
- Pillow >= 9.5.0
- tkinter (built-in)

# Project Documentation: National Flag Identification System

## Title Page
**Project Title:** National Flag Identification and Classification System  
**Student Name(s):** [Insert Name(s) Here]  
**ID Number:** [Insert ID(s) Here]  
**Course Name:** Computer Vision  
**Instructor Name:** Abey Bekele  
**Submission Date:** May 5, 2026

---

## Abstract
This project presents an automated system for identifying national flags using a two-stage Convolutional Neural Network (CNN) pipeline. The system is designed to classify 195 different national flags while effectively filtering out non-flag images (noise). The first stage employs a binary detector to determine if an input image is a flag, while the second stage identifies the specific country using a multi-class classifier based on the MobileNetV2 architecture. By utilizing transfer learning and extensive data augmentation, the system achieves a high classification accuracy of over 92%. The project includes a user-friendly Graphical User Interface (GUI) developed with Tkinter for real-time flag recognition.

---

## Introduction
### Background of the problem
Flags are primary symbols of national identity, and their recognition is a common task in various fields such as international logistics, maritime security, and educational software. However, automated flag recognition is challenging due to the high similarity between certain national flags (e.g., similar color schemes and horizontal/vertical stripes) and the presence of "noise" or non-flag images in real-world scenarios.

### Why this project is important
Traditional image recognition systems often struggle with "out-of-distribution" data, attempting to force a classification even when the object is not a flag. This project addresses that by implementing a specialized "Not-Flag" detection stage, ensuring reliability and robustness.

### Real-world application
*   **Automated Border Control:** Identifying the nationality of vehicles or personnel based on displayed flags.
*   **Digital Libraries:** Automatically tagging and categorizing historical flag documents.
*   **Educational Tools:** Interactive apps for students to learn about world geography and vexillology.

---

## Problem Statement
The goal is to develop a robust system that can:
1.  Distinguish between a national flag and random background noise (non-flag images).
2.  Accurately classify an image into one of 195 national flag categories.
3.  Operate with a high confidence threshold (0.7) to minimize false positives.

---

## Objectives
### General Objective:
To design and implement a computer vision system capable of accurate national flag detection and classification using deep learning techniques.

### Specific Objectives:
*   To implement a two-stage CNN pipeline (Binary Detector + Multi-class Classifier).
*   To utilize Transfer Learning with the MobileNetV2 architecture for efficient training.
*   To develop a data augmentation strategy to improve model generalization.
*   To create a GUI for interactive testing and real-time inference.

---

## Methodology
### Data collection
The dataset consists of 195 national flag categories. Each category contains multiple images representing variations in lighting, angle, and quality. A dedicated "binary" dataset was created for the first stage, containing "Flag" and "Not-Flag" samples.

### Preprocessing
1.  **Resizing:** All images are resized to 224x224 pixels to match the input requirements of the MobileNetV2 architecture.
2.  **Normalization:** Pixel values are scaled to the [0, 1] range.
3.  **Augmentation:** Techniques including rotation (30°), shifting, zooming (0.3), and horizontal flipping were used to expand the training set and prevent overfitting.

### Model/Algorithm used
*   **Primary Architecture:** Convolutional Neural Network (CNN).
*   **Transfer Learning:** MobileNetV2 (pre-trained on ImageNet) was used as the base model for both the detector and the classifier, with custom dense layers added for specific classification tasks.

### Training process
*   **Optimizer:** Adam with a learning rate of 0.001.
*   **Loss Function:** Categorical Crossentropy.
*   **Epochs:** 50 (with Early Stopping).
*   **Batch Size:** 32.

### Tools used:
*   **Python:** Core programming language.
*   **OpenCV:** Image processing and GUI display.
*   **TensorFlow / Keras:** Deep learning framework for model design and training.
*   **Matplotlib/Pandas:** Data visualization and result analysis.

---

## System Design
### Block Diagram
```mermaid
graph TD
    A[Input Image] --> B[Preprocessing]
    B --> C[Stage 1: Binary Detector]
    C -- "Not a Flag" --> D[Display: Not Flag Message]
    C -- "Flag Detected" --> E[Stage 2: Multi-class Classifier]
    E --> F[Confidence Check]
    F -- "< 0.7" --> D
    F -- ">= 0.7" --> G[Output: Country Name]
```

### Architecture of system
1.  **Input Layer:** 224x224x3 image.
2.  **Base Model:** MobileNetV2 feature extractor.
3.  **Global Average Pooling:** Reducing spatial dimensions.
4.  **Dense Layers:** 512 and 256 neurons with Batch Normalization and Dropout (0.5).
5.  **Output Layer:** Softmax activation (195 classes).

---

## Implementation
### Code Structure
*   `config.py`: Centralized settings and hyperparameters.
*   `model.py`: Definitions for CNN and Transfer Learning architectures.
*   `predict.py`: Logic for the two-stage inference pipeline.
*   `gui.py`: Tkinter-based user interface implementation.

### Important Functions
*   `predict_stage_1(image)`: Uses the binary model to filter noise.
*   `predict_stage_2(image)`: Uses the classifier to identify the country.
*   `create_transfer_learning_model()`: Dynamically builds the CNN architecture.

### Sample Code Snippet (Inference Logic)
```python
def predict_flag(image_path):
    # Stage 1: Detector
    is_flag, conf1 = detector.predict(img)
    if not is_flag:
        return "Not Flag"
        
    # Stage 2: Classifier
    label, conf2 = classifier.predict(img)
    if conf2 < 0.7:
        return "Not Flag (Low Confidence)"
    return label
```

---

## Results
### Performance Results
The model was evaluated on a held-out test set with the following metrics:
*   **Test Loss:** 0.2514
*   **Top-1 Accuracy:** 92.25%
*   **Top-5 Accuracy:** 98.31%

### Conclusion
The project successfully met its objectives by implementing a robust two-stage identification system. The integration of a binary detector significantly reduced false positives from non-flag images. With a Top-1 accuracy of 92.25%, the system demonstrates that deep learning combined with transfer learning is highly effective for complex multi-class identification tasks like national flags.

---

## References
1.  Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
2.  Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
3.  TensorFlow Documentation: https://www.tensorflow.org/
4.  OpenCV Documentation: https://docs.opencv.org/

---

## Appendix
### Dataset Sample
The dataset includes flags from 195 countries, including Ethiopia, USA, France, Japan, etc., along with a "not_flag" category containing random scenery, objects, and textures.

### Full Code
Available in the project repository:
*   [predict.py](file:///c:/Users/fikad/Documents/nationalflag/predict.py)
*   [gui.py](file:///c:/Users/fikad/Documents/nationalflag/gui.py)
*   [model.py](file:///c:/Users/fikad/Documents/nationalflag/model.py)

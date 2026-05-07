import os
import sys
import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import data_preprocessing

class TwoStagePredictor:
    def __init__(self):
        print("Loading Pipeline Models...")
        self.detector = None
        self.classifier = None
        self.country_names = []
        
        # Load Model 1
        if os.path.exists(config.DETECTOR_MODEL_PATH):
            self.detector = tf.keras.models.load_model(config.DETECTOR_MODEL_PATH)
            print("   Detector Loaded")
        else:
            print("   Detector not found!")
            
        # Load Model 2
        if os.path.exists(config.CLASSIFIER_MODEL_PATH):
            self.classifier = tf.keras.models.load_model(config.CLASSIFIER_MODEL_PATH)
            print("   Classifier Loaded")
        else:
            print("   Classifier not found!")
            
        # Load Country Names (excluding not_flag)
        if os.path.exists(config.DATA_DIR):
            self.country_names = sorted([d for d in os.listdir(config.DATA_DIR) 
                                       if os.path.isdir(config.DATA_DIR / d) and d.lower() != 'not_flag'])
            self.idx_to_country = {i: name for i, name in enumerate(self.country_names)}

    def preprocess(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img = img.resize(config.IMG_SIZE)
        img_array = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(img_array, axis=0)

    def predict(self, image_path):
        if not self.detector or not self.classifier:
            return "Models not loaded correctly."
            
        img_batch = self.preprocess(image_path)
        
        # --- STAGE 1: DETECTOR ---
        det_preds = self.detector.predict(img_batch, verbose=0)[0]
        # Assuming index 0 is 'flag' and index 1 is 'not_flag'
        is_flag_prob = det_preds[0] 
        is_not_flag_prob = det_preds[1]
        
        # Rule: If confidence < 0.7 or identified as not_flag
        if is_flag_prob < config.CONFIDENCE_THRESHOLD or is_not_flag_prob > is_flag_prob:
            return config.LOW_CONFIDENCE_MSG
            
        # --- STAGE 2: CLASSIFIER ---
        class_preds = self.classifier.predict(img_batch, verbose=0)[0]
        top_idx = np.argmax(class_preds)
        country = self.idx_to_country[top_idx]
        confidence = class_preds[top_idx]
        
        return f"Flag: {country} (Confidence: {confidence*100:.2f}%)"

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    args = parser.parse_args()
    
    predictor = TwoStagePredictor()
    result = predictor.predict(args.image)
    print(f"\nRESULT: {result}")

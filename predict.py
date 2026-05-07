# filepath: predict.py
"""
Prediction Script for National Flag Identification Model
Handles single image prediction and batch prediction
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf
import config
import data_preprocessing


class FlagPredictor:
    """Predictor class for national flag identification"""
    
    def __init__(self, model_path=None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to the trained model
        """
        self.model_path = model_path or config.BEST_MODEL_PATH
        self.model = None
        self.class_names = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
    def load_model(self):
        """Load the trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        
        print(f"📂 Loading model from: {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        
        # Load class names
        data_gen = data_preprocessing.FlagDataGenerator(
            data_dir=config.DATA_DIR,
            img_size=config.IMG_SIZE,
            batch_size=1
        )
        
        image_paths, labels = data_gen.load_dataset_info()
        self.class_names = data_gen.class_names
        self.class_to_idx = data_gen.class_to_idx
        self.idx_to_class = data_gen.idx_to_class
        
        print(f"   ✅ Model loaded successfully")
        print(f"   ✅ Number of classes: {len(self.class_names)}")
        
    def preprocess_image(self, image_path):
        """
        Preprocess an image for prediction
        
        Args:
            image_path: Path to the image file
        
        Returns:
            Preprocessed image array
        """
        # Load image
        img = Image.open(image_path).convert('RGB')
        
        # Resize
        img = img.resize(config.IMG_SIZE)
        
        # Convert to array and normalize
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0
        
        return img_array, img
    
    def predict_single(self, image_path, top_k=5, show_image=True):
        """
        Predict the flag for a single image
        
        Args:
            image_path: Path to the input image
            top_k: Number of top predictions to return
            show_image: Whether to display the image
        
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            self.load_model()
        
        # Preprocess image
        img_array, original_img = self.preprocess_image(image_path)
        
        # Add batch dimension
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)
        pred_probs = predictions[0]
        
        # Get top-k predictions
        top_k_indices = np.argsort(pred_probs)[-top_k:][::-1]
        top_k_probs = pred_probs[top_k_indices]
        
        # Create results
        threshold = getattr(config, 'CONFIDENCE_THRESHOLD', 0.5)
        top_class = self.idx_to_class[top_k_indices[0]]
        
        # An image is "not a flag" if the confidence is too low OR if the predicted class is 'not_flag'
        is_not_flag_class = (top_class.lower() == 'not_flag')
        is_flag = (top_k_probs[0] >= threshold) and not is_not_flag_class
        
        results = {
            'image_path': image_path,
            'predictions': [],
            'is_flag': bool(is_flag)
        }
        
        for idx, prob in zip(top_k_indices, top_k_probs):
            results['predictions'].append({
                'class': self.idx_to_class[idx],
                'index': int(idx),
                'probability': float(prob)
            })
        
        # Print results
        print("\n" + "=" * 60)
        print("🎯 FLAG IDENTIFICATION RESULTS")
        print("=" * 60)
        print(f"\n📷 Image: {os.path.basename(image_path)}")
        
        if not results['is_flag']:
            print(f"\n⚠️ WARNING: {config.NOT_A_FLAG_MSG} (Confidence: {top_k_probs[0]*100:.2f}%)")
            
        print("\n🏆 Top Predictions:")
        print("-" * 40)
        
        for i, pred in enumerate(results['predictions']):
            bar = "█" * int(pred['probability'] * 20)
            print(f"   {i+1}. {pred['class']:30s} {pred['probability']*100:5.2f}% {bar}")
        
        # Show image if requested
        if show_image:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8, 6))
            plt.imshow(original_img)
            
            display_title = results['predictions'][0]['class'] if results['is_flag'] else config.NOT_A_FLAG_MSG
            plt.title(f"Predicted: {display_title}")
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        
        return results
    
    def predict_batch(self, image_dir, top_k=5):
        """
        Predict flags for a batch of images
        
        Args:
            image_dir: Directory containing images
            top_k: Number of top predictions to return
        
        Returns:
            List of prediction results
        """
        if self.model is None:
            self.load_model()
        
        # Get all image files
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(image_extensions)]
        
        print(f"\n📂 Processing {len(image_files)} images...")
        
        results = []
        
        for i, img_file in enumerate(image_files):
            img_path = os.path.join(image_dir, img_file)
            
            try:
                # Preprocess
                img_array, _ = self.preprocess_image(img_path)
                img_batch = np.expand_dims(img_array, axis=0)
                
                # Predict
                predictions = self.model.predict(img_batch, verbose=0)
                pred_probs = predictions[0]
                
                # Get top prediction
                top_idx = np.argmax(pred_probs)
                top_prob = pred_probs[top_idx]
                
                threshold = getattr(config, 'CONFIDENCE_THRESHOLD', 0.5)
                is_flag = top_prob >= threshold
                pred_class = self.idx_to_class[top_idx] if is_flag else config.NOT_A_FLAG_MSG
                
                results.append({
                    'image': img_file,
                    'predicted_class': pred_class,
                    'confidence': float(top_prob),
                    'is_flag': bool(is_flag)
                })
                
                status_str = "✓" if is_flag else "⚠️"
                print(f"   [{i+1}/{len(image_files)}] {img_file} → {pred_class} ({top_prob*100:.2f}%) {status_str}")
                
            except Exception as e:
                print(f"   ⚠️ Error processing {img_file}: {e}")
        
        return results
    
    def predict_from_url(self, url, top_k=5):
        """
        Predict flag from image URL
        
        Args:
            url: URL of the image
            top_k: Number of top predictions
        
        Returns:
            Prediction results
        """
        import urllib.request
        from io import BytesIO
        
        # Download image
        print(f"📥 Downloading image from: {url}")
        
        try:
            with urllib.request.urlopen(url) as response:
                img_data = response.read()
                img = Image.open(BytesIO(img_data)).convert('RGB')
            
            # Preprocess
            img = img.resize(config.IMG_SIZE)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
            
            # Predict
            predictions = self.model.predict(img_batch, verbose=0)
            pred_probs = predictions[0]
            
            # Get top-k
            top_k_indices = np.argsort(pred_probs)[-top_k:][::-1]
            top_k_probs = pred_probs[top_k_indices]
            
            threshold = getattr(config, 'CONFIDENCE_THRESHOLD', 0.5)
            is_flag = top_k_probs[0] >= threshold
            
            results = {
                'url': url,
                'predictions': [
                    {'class': self.idx_to_class[idx], 'probability': float(prob)}
                    for idx, prob in zip(top_k_indices, top_k_probs)
                ],
                'is_flag': bool(is_flag)
            }
            
            if not is_flag:
                print(f"\n⚠️ WARNING: {config.NOT_A_FLAG_MSG} (Confidence: {top_k_probs[0]*100:.2f}% < {threshold*100:.2f}%)")
                
            print("\n🏆 Top Predictions:")
            for i, pred in enumerate(results['predictions']):
                print(f"   {i+1}. {pred['class']}: {pred['probability']*100:.2f}%")
            
            return results
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None


def predict_from_camera():
    """Predict flag from camera capture"""
    import cv2
    
    print("\n📷 Starting camera capture...")
    print("   Press 'q' to quit, 's' to capture and predict")
    
    # Load model
    predictor = FlagPredictor()
    predictor.load_model()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Display frame
        cv2.imshow('Flag Identification - Press q to quit, s to capture', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save frame
            temp_path = config.OUTPUT_DIR / "temp_capture.jpg"
            cv2.imwrite(str(temp_path), frame)
            
            # Predict
            results = predictor.predict_single(str(temp_path), show_image=False)
            
            # Show top prediction on frame
            top_class = results['predictions'][0]['class']
            top_prob = results['predictions'][0]['probability']
            is_flag = results.get('is_flag', True)
            
            if not is_flag:
                display_text = "Not a Flag / Unknown"
                color = (0, 165, 255) # Orange in BGR
            else:
                display_text = f"Flag: {top_class}"
                color = (0, 255, 0)
            
            cv2.putText(frame, display_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Confidence: {top_prob*100:.2f}%", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            cv2.imshow('Result', frame)
            cv2.waitKey(3000)
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """Main prediction function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict National Flag')
    parser.add_argument('--image', type=str, help='Path to image file')
    parser.add_argument('--dir', type=str, help='Path to image directory')
    parser.add_argument('--url', type=str, help='Image URL')
    parser.add_argument('--camera', action='store_true', help='Use camera')
    parser.add_argument('--model', type=str, default=None, help='Model path')
    parser.add_argument('--top-k', type=int, default=5, help='Top K predictions')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = FlagPredictor(args.model)
    
    if args.camera:
        predict_from_camera()
    elif args.image:
        predictor.predict_single(args.image, args.top_k)
    elif args.dir:
        results = predictor.predict_batch(args.dir, args.top_k)
        print(f"\n✅ Processed {len(results)} images")
    elif args.url:
        predictor.predict_from_url(args.url, args.top_k)
    else:
        print("Please specify --image, --dir, --url, or --camera")


if __name__ == "__main__":
    main()
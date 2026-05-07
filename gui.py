# filepath: gui.py
"""
GUI Application for National Flag Identification
User-friendly interface for flag prediction
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
import config
import data_preprocessing


class FlagIdentificationGUI:
    """GUI Application for National Flag Identification"""
    
    def __init__(self, root):
        """
        Initialize the GUI application
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("🏳️ National Flag Identification")
        self.root.geometry("900x700")
        self.root.configure(bg="#f0f0f0")
        
        # Models and classes
        self.detector = None
        self.classifier = None
        self.country_names = []
        self.idx_to_country = {}
        
        # UI Elements
        self.image_label = None
        self.result_label = None
        self.confidence_label = None
        self.canvas = None
        self.current_image = None
        
        # Setup UI
        self.setup_ui()
        
        # Load models in background
        self.root.after(100, self.load_models)
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = tk.Label(
            self.root,
            text="🏳️ National Flag Identification",
            font=("Helvetica", 24, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        title_label.pack(pady=20)
        
        # Main frame
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left frame - Image display
        left_frame = tk.Frame(main_frame, bg="#f0f0f0")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Canvas for image
        self.canvas = tk.Canvas(
            left_frame,
            width=400,
            height=400,
            bg="#ffffff",
            highlightthickness=2,
            highlightbackground="#bdc3c7"
        )
        self.canvas.pack(pady=10)
        
        # Buttons frame
        button_frame = tk.Frame(left_frame, bg="#f0f0f0")
        button_frame.pack(pady=10)
        
        # Upload button
        upload_btn = tk.Button(
            button_frame,
            text="📁 Upload Image",
            command=self.upload_image,
            font=("Helvetica", 12),
            bg="#3498db",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2"
        )
        upload_btn.grid(row=0, column=0, padx=5)
        
        # Camera button
        camera_btn = tk.Button(
            button_frame,
            text="📷 Capture",
            command=self.capture_image,
            font=("Helvetica", 12),
            bg="#2ecc71",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2"
        )
        camera_btn.grid(row=0, column=1, padx=5)
        
        # Clear button
        clear_btn = tk.Button(
            button_frame,
            text="🗑️ Clear",
            command=self.clear_image,
            font=("Helvetica", 12),
            bg="#e74c3c",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2"
        )
        clear_btn.grid(row=0, column=2, padx=5)
        
        # Right frame - Results
        right_frame = tk.Frame(main_frame, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)
        
        # Results title
        results_title = tk.Label(
            right_frame,
            text="📊 Pipeline Results",
            font=("Helvetica", 16, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        results_title.pack(pady=10)
        
        # Results frame
        results_frame = tk.Frame(right_frame, bg="#ffffff", relief=tk.SUNKEN, bd=2)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Detector Stage
        det_title = tk.Label(
            results_frame,
            text="Stage 1: Detector",
            font=("Helvetica", 10, "bold"),
            bg="#ffffff",
            fg="#7f8c8d"
        )
        det_title.pack(pady=(10, 0))
        
        self.det_status_label = tk.Label(
            results_frame,
            text="--",
            font=("Helvetica", 12),
            bg="#ffffff"
        )
        self.det_status_label.pack(pady=5)
        
        tk.Frame(results_frame, height=1, bg="#bdc3c7").pack(fill=tk.X, padx=20, pady=10)
        
        # Predicted flag label
        pred_title = tk.Label(
            results_frame,
            text="Stage 2: Country Prediction",
            font=("Helvetica", 12),
            bg="#ffffff",
            fg="#7f8c8d"
        )
        pred_title.pack(pady=(10, 5))
        
        self.result_label = tk.Label(
            results_frame,
            text="--",
            font=("Helvetica", 20, "bold"),
            bg="#ffffff",
            fg="#2c3e50"
        )
        self.result_label.pack(pady=5)
        
        # Confidence label
        self.confidence_label = tk.Label(
            results_frame,
            text="--",
            font=("Helvetica", 16),
            bg="#ffffff",
            fg="#27ae60"
        )
        self.confidence_label.pack(pady=5)
        
        # Top 5 predictions
        top5_title = tk.Label(
            results_frame,
            text="Top 5 Alternatives:",
            font=("Helvetica", 12, "bold"),
            bg="#ffffff",
            fg="#2c3e50"
        )
        top5_title.pack(pady=(20, 5))
        
        # Top 5 listbox
        self.top5_listbox = tk.Listbox(
            results_frame,
            font=("Helvetica", 10),
            height=6,
            width=30,
            bg="#ecf0f1",
            relief=tk.FLAT
        )
        self.top5_listbox.pack(pady=10, padx=20)
        
        # Status bar
        self.status_label = tk.Label(
            self.root,
            text="Initializing...",
            font=("Helvetica", 10),
            bg="#34495e",
            fg="white",
            anchor=tk.W,
            padx=10
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
    
    def load_models(self):
        """Load the two-stage pipeline models"""
        try:
            # Load Detector
            if os.path.exists(config.DETECTOR_MODEL_PATH):
                self.detector = tf.keras.models.load_model(config.DETECTOR_MODEL_PATH)
                print("Detector Loaded")
            else:
                self.status_label.config(text="⚠️ Detector model not found. Using fallback if available...")

            # Load Classifier
            if os.path.exists(config.CLASSIFIER_MODEL_PATH):
                self.classifier = tf.keras.models.load_model(config.CLASSIFIER_MODEL_PATH)
                print("Classifier Loaded")
            elif os.path.exists(config.BEST_MODEL_PATH):
                self.classifier = tf.keras.models.load_model(config.BEST_MODEL_PATH)
                print("Using best_flag_model.h5 as fallback classifier")
            
            # Load Country Names
            if os.path.exists(config.DATA_DIR):
                self.country_names = sorted([d for d in os.listdir(config.DATA_DIR) 
                                           if os.path.isdir(config.DATA_DIR / d) and d.lower() != 'not_flag'])
                self.idx_to_country = {i: name for i, name in enumerate(self.country_names)}
            
            if self.detector and self.classifier:
                self.status_label.config(text=f"✅ Pipeline ready - {len(self.country_names)} countries supported")
            else:
                self.status_label.config(text="⚠️ One or more models missing. Training recommended.")
            
        except Exception as e:
            self.status_label.config(text=f"❌ Error loading pipeline: {e}")
            messagebox.showerror("Error", f"Error loading models: {e}")
    
    def upload_image(self):
        """Upload an image for prediction"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif")]
        )
        if file_path:
            self.predict_image(file_path)
    
    def capture_image(self):
        """Capture image from camera"""
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            if ret:
                temp_path = Path(config.OUTPUT_DIR) / "capture.jpg"
                cv2.imwrite(str(temp_path), frame)
                self.predict_image(str(temp_path))
        except Exception as e:
            messagebox.showerror("Error", f"Camera error: {e}")
    
    def clear_image(self):
        """Clear current results"""
        self.canvas.delete("all")
        self.current_image = None
        self.result_label.config(text="--")
        self.confidence_label.config(text="--")
        self.det_status_label.config(text="--", fg="black")
        self.top5_listbox.delete(0, tk.END)
    
    def predict_image(self, image_path):
        """Run the full two-stage prediction pipeline"""
        if not self.detector or not self.classifier:
            messagebox.showwarning("Warning", "Pipeline models not fully loaded")
            return
        
        try:
            self.status_label.config(text="🔄 Analyzing image...")
            
            # Preprocess
            img = Image.open(image_path).convert('RGB')
            disp_img = img.copy()
            disp_img.thumbnail((380, 380))
            self.current_image = ImageTk.PhotoImage(disp_img)
            self.canvas.delete("all")
            self.canvas.create_image(200, 200, image=self.current_image)
            
            img_resized = img.resize(config.IMG_SIZE)
            img_array = np.array(img_resized, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
            
            # STAGE 1: DETECTOR
            det_preds = self.detector.predict(img_batch, verbose=0)[0]
            is_flag_prob = det_preds[0]
            is_not_flag_prob = det_preds[1]
            
            is_flag_detected = (is_flag_prob >= config.CONFIDENCE_THRESHOLD) and (is_flag_prob > is_not_flag_prob)
            
            if not is_flag_detected:
                self.det_status_label.config(text=f"REJECTED: Probable Noise ({is_not_flag_prob*100:.1f}%)", fg="#e74c3c")
                self.result_label.config(text=config.NOT_A_FLAG_MSG, fg="#e74c3c")
                self.confidence_label.config(text=f"Det: {is_flag_prob*100:.1f}%", fg="#e74c3c")
                self.top5_listbox.delete(0, tk.END)
                self.status_label.config(text="❌ Input rejected by detector")
                return
            
            self.det_status_label.config(text=f"PASSED: Flag Detected ({is_flag_prob*100:.1f}%)", fg="#27ae60")
            
            # STAGE 2: CLASSIFIER
            class_preds = self.classifier.predict(img_batch, verbose=0)[0]
            top5_idx = np.argsort(class_preds)[-5:][::-1]
            top_country = self.idx_to_country[top5_idx[0]]
            top_prob = class_preds[top5_idx[0]]
            
            # Check if classifier meets threshold
            if top_prob < config.CONFIDENCE_THRESHOLD:
                self.result_label.config(text=config.NOT_A_FLAG_MSG, fg="#e74c3c")
                self.confidence_label.config(text=f"{top_prob*100:.2f}% (Low)", fg="#e74c3c")
                self.status_label.config(text=f"❌ Rejected: Low classification confidence ({top_prob*100:.1f}%)")
            else:
                self.result_label.config(text=top_country, fg="#2c3e50")
                self.confidence_label.config(text=f"{top_prob*100:.2f}%", fg="#27ae60")
                self.status_label.config(text=f"✅ Result: {top_country}")
            
            # Update alternatives
            self.top5_listbox.delete(0, tk.END)
            for i, idx in enumerate(top5_idx):
                name = self.idx_to_country[idx]
                prob = class_preds[idx]
                self.top5_listbox.insert(tk.END, f"{i+1}. {name}: {prob*100:.1f}%")
            
        except Exception as e:
            self.status_label.config(text=f"❌ Error: {e}")
            messagebox.showerror("Error", f"Pipeline error: {e}")

def main():
    root = tk.Tk()
    app = FlagIdentificationGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
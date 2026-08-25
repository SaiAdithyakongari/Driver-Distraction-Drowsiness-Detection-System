import os
import sys
import cv2
import numpy as np
import tensorflow as tf

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def predict_single_image(image_path):
    models_dir = os.path.join(config.BASE_DIR, "models")
    model_path = os.path.join(models_dir, "eye_model.keras")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained model file not found at: {model_path}. Train the model first.")
        sys.exit(1)
        
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file not found at: {image_path}")
        sys.exit(1)
        
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Load image in Grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ERROR] Failed to load image at: {image_path}. Ensure it is a valid image file.")
        sys.exit(1)
        
    # Resize to configured training size
    img_resized = cv2.resize(img, config.EYE_IMAGE_SIZE)
    
    # Add batch and channel dimensions to match network shape (1, height, width, 1)
    img_input = np.expand_dims(img_resized, axis=(0, -1))
    
    # Run prediction
    prediction_prob = model.predict(img_input, verbose=0)[0][0]
    
    # Threshold at 0.5 (closed < 0.5, open >= 0.5)
    if prediction_prob >= 0.5:
        prediction = "OPEN"
        confidence = prediction_prob * 100
    else:
        prediction = "CLOSED"
        confidence = (1.0 - prediction_prob) * 100
        
    print(f"\n====================================")
    print(f"IMAGE PREDICTION DETAILS")
    print(f"====================================")
    print(f"Image Path: {image_path}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"====================================\n")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python training/predict_eye.py <path_to_image>")
        sys.exit(1)
        
    predict_single_image(sys.argv[1])
stream = False

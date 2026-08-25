import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def evaluate_model():
    models_dir = os.path.join(config.BASE_DIR, "models")
    processed_dir = os.path.join(config.BASE_DIR, "dataset", "eye", "processed")
    
    model_path = os.path.join(models_dir, "eye_model.keras")
    test_path = os.path.join(processed_dir, "test")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained model file not found at: {model_path}")
        sys.exit(1)
        
    if not os.path.exists(test_path):
        print(f"[ERROR] Test dataset folder not found at: {test_path}")
        sys.exit(1)
        
    print(f"Loading best trained model from: {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print("Loading test dataset...")
    # Shuffle=False is essential to keep the labels and predictions aligned
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_path,
        labels='inferred',
        label_mode='binary',
        color_mode='grayscale',
        batch_size=config.EYE_BATCH_SIZE,
        image_size=config.EYE_IMAGE_SIZE,
        shuffle=False
    )
    
    # Extract true labels
    print("Extracting test ground truth labels...")
    y_true = []
    for _, labels in test_ds:
        y_true.extend(labels.numpy().flatten())
    y_true = np.array(y_true, dtype=int)
    
    # Run predictions
    print("Running model predictions on test dataset...")
    raw_predictions = model.predict(test_ds, verbose=1)
    
    # Binary threshold (0.5)
    y_pred = (raw_predictions >= 0.5).astype(int).flatten()
    
    # Calculate performance metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    # Formatted evaluation printout
    print("\n" + "=" * 36)
    print("EYE MODEL EVALUATION")
    print("=" * 36)
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")
    print("-" * 36)
    print("Confusion Matrix:")
    print("              Predicted")
    print("             Closed Open")
    print(f"Actual Closed   {cm[0, 0]:<5}  {cm[0, 1]:<5}")
    print(f"Actual Open     {cm[1, 0]:<5}  {cm[1, 1]:<5}")
    print("=" * 36 + "\n")

if __name__ == '__main__':
    evaluate_model()

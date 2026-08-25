import os
import sys
import json
import tensorflow as tf
import matplotlib.pyplot as plt

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def build_model(img_size):
    """
    Builds the CNN model for eye state classification.
    Input -> Conv2D -> MaxPooling -> Conv2D -> MaxPooling -> Conv2D -> MaxPooling -> Flatten -> Dense -> Dropout -> Output
    """
    # Fix random seed for reproducibility
    tf.random.set_seed(config.RANDOM_SEED)

    model = tf.keras.Sequential([
        # Input layer (grayscale image: height x width x 1 channel)
        tf.keras.layers.Input(shape=(img_size[0], img_size[1], 1)),
        
        # 1. Image Normalization: rescale values from [0, 255] to [0, 1]
        tf.keras.layers.Rescaling(1.0 / 255.0),
        
        # 2. Data Augmentation (active only during training)
        tf.keras.layers.RandomRotation(factor=0.05, fill_mode='reflect', seed=config.RANDOM_SEED),
        tf.keras.layers.RandomZoom(height_factor=0.05, width_factor=0.05, fill_mode='reflect', seed=config.RANDOM_SEED),
        tf.keras.layers.RandomTranslation(height_factor=0.05, width_factor=0.05, fill_mode='reflect', seed=config.RANDOM_SEED),
        
        # Conv Layer 1
        tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Conv Layer 2
        tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Conv Layer 3
        tf.keras.layers.Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Flatten and dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.5, seed=config.RANDOM_SEED),
        
        # Sigmoid output layer for binary classification: 0 (closed), 1 (open)
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    return model

def train_model():
    processed_dir = os.path.join(config.BASE_DIR, "dataset", "eye", "processed")
    models_dir = os.path.join(config.BASE_DIR, "models")
    outputs_dir = os.path.join(config.BASE_DIR, "training", "outputs")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    train_path = os.path.join(processed_dir, "train")
    val_path = os.path.join(processed_dir, "validation")
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print("[ERROR] Train/validation datasets not prepared. Run prepare_eye_dataset.py first.")
        sys.exit(1)
        
    print("Loading datasets...")
    # Load training dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_path,
        labels='inferred',
        label_mode='binary',
        color_mode='grayscale',
        batch_size=config.EYE_BATCH_SIZE,
        image_size=config.EYE_IMAGE_SIZE,
        seed=config.RANDOM_SEED
    )
    
    # Load validation dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_path,
        labels='inferred',
        label_mode='binary',
        color_mode='grayscale',
        batch_size=config.EYE_BATCH_SIZE,
        image_size=config.EYE_IMAGE_SIZE,
        seed=config.RANDOM_SEED
    )
    
    # Class order check (ensures closed is index 0, open is index 1)
    class_names = train_ds.class_names
    print(f"Class names: {class_names} -> closed corresponds to 0, open to 1.")

    # Optimize datasets performance using caching and prefetching
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    
    # Build model
    model = build_model(config.EYE_IMAGE_SIZE)
    model.summary()
    
    # Compile
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.EYE_LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Define Callbacks
    # Early Stopping to halt training if validation loss stops improving
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
    
    # Model Checkpoint to save only the best Keras weights/model
    checkpoint_path = os.path.join(models_dir, "eye_model.keras")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Train the model
    print(f"Training for up to {config.EYE_EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EYE_EPOCHS,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    # Save training history JSON
    history_dict = history.history
    history_json_path = os.path.join(models_dir, "eye_training_history.json")
    with open(history_json_path, 'w') as f:
        json.dump(history_dict, f, indent=4)
    print(f"Saved training history to: {history_json_path}")
    
    # Plot and save Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.plot(history_dict['accuracy'], label='Train Accuracy', color='#3b82f6', linewidth=2)
    plt.plot(history_dict['val_accuracy'], label='Val Accuracy', color='#10b981', linewidth=2)
    plt.title('Eye CNN Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    acc_chart_path = os.path.join(outputs_dir, "eye_accuracy.png")
    plt.savefig(acc_chart_path, dpi=150)
    plt.close()
    
    # Plot and save Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(history_dict['loss'], label='Train Loss', color='#ef4444', linewidth=2)
    plt.plot(history_dict['val_loss'], label='Val Loss', color='#f59e0b', linewidth=2)
    plt.title('Eye CNN Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    loss_chart_path = os.path.join(outputs_dir, "eye_loss.png")
    plt.savefig(loss_chart_path, dpi=150)
    plt.close()
    
    print(f"Accuracy history plot saved to: {acc_chart_path}")
    print(f"Loss history plot saved to: {loss_chart_path}")
    print("CNN Training execution complete.")

if __name__ == '__main__':
    train_model()

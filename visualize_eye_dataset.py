import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def visualize_dataset():
    processed_dir = os.path.join(config.BASE_DIR, "dataset", "eye", "processed")
    output_dir = os.path.join(config.BASE_DIR, "training", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(processed_dir):
        print("[ERROR] Processed dataset folder not found. Please run prepare_eye_dataset.py first.")
        sys.exit(1)
        
    splits = ['train', 'validation', 'test']
    classes = ['open', 'closed']
    
    # 1. Print Class Distribution
    print("\n====================================")
    print("DATASET CLASS DISTRIBUTION")
    print("====================================")
    
    counts = {split: {} for split in splits}
    for split in splits:
        print(f"Split: {split.upper()}")
        for cls in classes:
            cls_path = os.path.join(processed_dir, split, cls)
            if os.path.exists(cls_path):
                num_files = len([f for f in os.listdir(cls_path) if f.lower().endswith('.png')])
            else:
                num_files = 0
            counts[split][cls] = num_files
            print(f"  {cls.capitalize()}: {num_files} images")
            
        split_total = sum(counts[split].values())
        print(f"  Total {split.capitalize()}: {split_total} images")
        print("-" * 36)
        
    grand_total = sum(sum(counts[s].values()) for s in splits)
    print(f"Grand Total Dataset: {grand_total} images")
    print("====================================\n")

    # 2. Generate and save sample image grid
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.patch.set_facecolor('#0f111a')  # Dark theme matching dashboard background
    fig.suptitle("MRL Eye Dataset - Sample Image Visualizer", fontsize=16, color='#f3f4f6', fontweight='bold')
    
    # Target grid items: 4 open in row 0, 4 closed in row 1
    np.random.seed(config.RANDOM_SEED)
    
    for row_idx, cls in enumerate(classes):
        cls_dir = os.path.join(processed_dir, 'train', cls)
        all_files = [f for f in os.listdir(cls_dir) if f.lower().endswith('.png')]
        
        if len(all_files) < 4:
            print(f"[WARNING] Not enough images in {cls_dir} to visualize samples.")
            continue
            
        selected_files = np.random.choice(all_files, 4, replace=False)
        
        for col_idx, file_name in enumerate(selected_files):
            ax = axes[row_idx, col_idx]
            img_path = os.path.join(cls_dir, file_name)
            
            # Read as grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            # Resize for visual consistency if needed, keeping original resolution for showing MRL dimensions
            h, w = img.shape
            
            ax.imshow(img, cmap='gray')
            ax.set_title(f"CLASS: {cls.upper()}\n({w}x{h})", color='#3b82f6' if cls == 'open' else '#ef4444', fontsize=10, fontweight='bold')
            ax.axis('off')
            ax.set_facecolor('#0f111a')
            
    plt.tight_layout()
    
    # Save the output visualization image
    visualization_path = os.path.join(output_dir, "eye_dataset_visual.png")
    plt.savefig(visualization_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=150)
    plt.close()
    
    print(f"Dataset samples visualization figure successfully saved to: {visualization_path}")

if __name__ == '__main__':
    visualize_dataset()

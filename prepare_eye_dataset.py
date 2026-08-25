import os
import shutil
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def parse_filename(filename):
    """
    Parses an MRL Eye Dataset filename.
    Format: subjectID_imageID_gender_glasses_eyeState_reflectance_lighting_sensor.png
    Example: s0001_00001_0_0_0_0_0_01.png
    Index 4 (5th element) is the eyeState:
      0 - closed
      1 - open
    Returns the string class label ('closed' or 'open') or None if invalid.
    """
    parts = filename.split('_')
    if len(parts) < 5:
        return None
    
    eye_state = parts[4]
    if eye_state == '0':
        return 'closed'
    elif eye_state == '1':
        return 'open'
    else:
        return None

def copy_file(src, dst):
    """
    Copies a single file. Returns True if success.
    """
    try:
        shutil.copy2(src, dst)
        return True
    except Exception as e:
        logging.error(f"Error copying {src} to {dst}: {e}")
        return False

def prepare_dataset():
    # Source paths
    raw_dir = os.path.join(config.BASE_DIR, "dataset", "eye", "raw", "MRL_Eye_Dataset")
    processed_dir = os.path.join(config.BASE_DIR, "dataset", "eye", "processed")
    
    if not os.path.exists(raw_dir):
        logging.error(f"Raw dataset folder not found at: {raw_dir}")
        print(f"MRL Eye Dataset is not present.")
        sys.exit(1)
        
    logging.info("Checking raw dataset directory...")
    subject_dirs = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d)) and d.startswith('s')]
    subject_dirs.sort()
    
    if not subject_dirs:
        logging.error(f"No subject folders (e.g. s0001) found inside raw dataset at: {raw_dir}")
        sys.exit(1)
        
    logging.info(f"Found {len(subject_dirs)} subject directories.")

    # Subject-level splits to avoid data leakage
    # 70% train (25 subjects), 15% validation (6 subjects), 15% test (6 subjects)
    train_subjects = set(subject_dirs[:25])
    val_subjects = set(subject_dirs[25:31])
    test_subjects = set(subject_dirs[31:])

    logging.info(f"Train subjects ({len(train_subjects)}): {list(train_subjects)}")
    logging.info(f"Validation subjects ({len(val_subjects)}): {list(val_subjects)}")
    logging.info(f"Test subjects ({len(test_subjects)}): {list(test_subjects)}")

    # Target folders
    splits = ['train', 'validation', 'test']
    classes = ['open', 'closed']
    
    # Initialize empty stat counter
    stats = {split: {cls: 0 for cls in classes} for split in splits}

    # Ensure processed folders exist, and clear them if they exist to avoid duplicate files
    logging.info("Cleaning and preparing processed directories...")
    for split in splits:
        for cls in classes:
            target_path = os.path.join(processed_dir, split, cls)
            if os.path.exists(target_path):
                shutil.rmtree(target_path)
            os.makedirs(target_path, exist_ok=True)

    # Gather all file copy tasks
    tasks = []
    
    for subject in subject_dirs:
        subject_path = os.path.join(raw_dir, subject)
        
        # Determine split
        if subject in train_subjects:
            split = 'train'
        elif subject in val_subjects:
            split = 'validation'
        elif subject in test_subjects:
            split = 'test'
        else:
            continue
            
        for filename in os.listdir(subject_path):
            if not filename.lower().endswith('.png'):
                continue
                
            cls = parse_filename(filename)
            if cls is None:
                logging.warning(f"Skipping file with unrecognized label: {filename}")
                continue
                
            src_file = os.path.join(subject_path, filename)
            dst_file = os.path.join(processed_dir, split, cls, filename)
            
            tasks.append((src_file, dst_file, split, cls))

    logging.info(f"Submitting {len(tasks)} files to copy queue...")
    
    # Perform copying using ThreadPoolExecutor for speed
    copied_count = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_info = {
            executor.submit(copy_file, src, dst): (split, cls) 
            for src, dst, split, cls in tasks
        }
        
        for future in as_completed(future_to_info):
            split, cls = future_to_info[future]
            success = future.result()
            if success:
                stats[split][cls] += 1
                copied_count += 1
                if copied_count % 10000 == 0:
                    logging.info(f"Copied {copied_count}/{len(tasks)} files...")

    # Statistics reporting
    total_train = stats['train']['open'] + stats['train']['closed']
    total_val = stats['validation']['open'] + stats['validation']['closed']
    total_test = stats['test']['open'] + stats['test']['closed']
    total_all = total_train + total_val + total_test

    print("\n" + "=" * 36)
    print("MRL EYE DATASET SUMMARY")
    print("=" * 36)
    print("Training:")
    print(f"  Open:   {stats['train']['open']}")
    print(f"  Closed: {stats['train']['closed']}")
    print(f"  Total:  {total_train}")
    print("-" * 36)
    print("Validation:")
    print(f"  Open:   {stats['validation']['open']}")
    print(f"  Closed: {stats['validation']['closed']}")
    print(f"  Total:  {total_val}")
    print("-" * 36)
    print("Test:")
    print(f"  Open:   {stats['test']['open']}")
    print(f"  Closed: {stats['test']['closed']}")
    print(f"  Total:  {total_test}")
    print("=" * 36)
    print(f"Grand Total: {total_all}")
    print("=" * 36 + "\n")

if __name__ == '__main__':
    prepare_dataset()

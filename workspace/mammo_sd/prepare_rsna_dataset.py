import pandas as pd
import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Configuration
RSNA_MAMMO_DATA_PATH = os.path.expanduser("~/project/mammo_sd/data/rsna-breast-cancer-detection")
RSNA_MAMMO_TRAIN_CSV = RSNA_MAMMO_DATA_PATH + '/rsna_mammo_train.csv'
RSNA_MAMMO_TEST_CSV = RSNA_MAMMO_DATA_PATH + '/rsna_mammo_test.csv'
SOURCE_IMAGE_DIR = RSNA_MAMMO_DATA_PATH + "/RSNA_MAMMO_1080_JPG"
OUTPUT_DIR = os.path.expanduser("~/project/mammo_sd/data/rsna-mammo-paired")
VAL_SPLIT = 0.05  # 5% for validation

def find_paired_images(df):
    """
    Find paired images (same patient_id, same laterality, different view position).
    Returns a list of tuples (cc_row, mlo_row).
    """
    paired_images = []
    
    # Group by patient_id and laterality
    grouped = df.groupby(['patient_id', 'laterality'])
    
    for (patient_id, laterality), group in grouped:
        # Check if we have both CC and MLO views
        cc_rows = group[group['view'] == 'CC']
        mlo_rows = group[group['view'] == 'MLO']
        
        if len(cc_rows) == 1 and len(mlo_rows) == 1:
            cc_row = cc_rows.iloc[0]
            mlo_row = mlo_rows.iloc[0]
            paired_images.append((cc_row, mlo_row))
    
    return paired_images

def create_output_structure():
    """Create the output directory structure."""
    for view in ['CC', 'MLO']:
        for split in ['train', 'val', 'test']:
            path = os.path.join(OUTPUT_DIR, view, split)
            os.makedirs(path, exist_ok=True)
    print(f"Created output directory structure at {OUTPUT_DIR}")

def copy_paired_images(paired_images, split_name):
    """
    Copy paired images to the appropriate directories.
    
    Args:
        paired_images: List of (cc_row, mlo_row) tuples
        split_name: 'train', 'val', or 'test'
    """
    for idx, (cc_row, mlo_row) in enumerate(tqdm(paired_images, desc=f"Copying {split_name}")):
        patient_id = str(cc_row['patient_id'])
        
        # Source paths
        cc_src = os.path.join(SOURCE_IMAGE_DIR, f"{patient_id}/{cc_row['image_id']}_resized.jpg")
        mlo_src = os.path.join(SOURCE_IMAGE_DIR, f"{patient_id}/{mlo_row['image_id']}_resized.jpg")
        
        # Create a unique base name for the pair
        # Format: {patient_id}_{laterality}_{CC/MLO}.jpg
        laterality = cc_row['laterality']
        base_name = f"{patient_id}_{laterality}"
        
        # Destination paths
        cc_dst = os.path.join(OUTPUT_DIR, 'CC', split_name, f"{base_name}_CC.jpg")
        mlo_dst = os.path.join(OUTPUT_DIR, 'MLO', split_name, f"{base_name}_MLO.jpg")
        
        # Copy files
        try:
            if os.path.exists(cc_src):
                shutil.copy2(cc_src, cc_dst)
            else:
                print(f"Warning: Source file not found: {cc_src}")
            
            if os.path.exists(mlo_src):
                shutil.copy2(mlo_src, mlo_dst)
            else:
                print(f"Warning: Source file not found: {mlo_src}")
        except Exception as e:
            print(f"Error copying pair {base_name}: {e}")

def main():
    # Load CSVs
    print(f"Loading training CSV from {RSNA_MAMMO_TRAIN_CSV}")
    train_df = pd.read_csv(RSNA_MAMMO_TRAIN_CSV)
    print(f"Total training images: {len(train_df)}")
    
    print(f"Loading test CSV from {RSNA_MAMMO_TEST_CSV}")
    test_df = pd.read_csv(RSNA_MAMMO_TEST_CSV)
    print(f"Total test images: {len(test_df)}")
    
    # Filter to only CC and MLO views
    train_df = train_df[train_df['view'].isin(['CC', 'MLO'])]
    test_df = test_df[test_df['view'].isin(['CC', 'MLO'])]
    
    # Find paired images
    print("Finding paired images in training set...")
    train_pairs = find_paired_images(train_df)
    print(f"Found {len(train_pairs)} training paired images")
    
    print("Finding paired images in test set...")
    test_pairs = find_paired_images(test_df)
    print(f"Found {len(test_pairs)} test paired images")
    
    # Split training into train and val
    if len(train_pairs) > 0:
        train_pairs, val_pairs = train_test_split(
            train_pairs, 
            test_size=VAL_SPLIT, 
            random_state=42
        )
        print(f"After split - Train: {len(train_pairs)}, Val: {len(val_pairs)}")
    else:
        val_pairs = []
        print("No validation pairs created")
    
    # Create output structure
    create_output_structure()
    
    # Copy images
    print("\nCopying images...")
    copy_paired_images(train_pairs, 'train')
    copy_paired_images(val_pairs, 'val')
    copy_paired_images(test_pairs, 'test')
    
    print("\nDataset preparation complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs: {len(val_pairs)}")
    print(f"Test pairs: {len(test_pairs)}")
    print(f"Total pairs: {len(train_pairs) + len(val_pairs) + len(test_pairs)}")

if __name__ == "__main__":
    main()

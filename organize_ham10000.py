"""
organize_ham10000.py - Organize HAM10000 dataset by reading metadata and organizing images
into proper class folders matching the HAM10000 classes.
"""

import os
import pandas as pd
import shutil
from pathlib import Path

def organize_ham10000():
    """Organize HAM10000 images into class folders based on metadata"""
    
    # Paths
    archive_dir = Path("dataset/train/archive")
    metadata_path = archive_dir / "HAM10000_metadata.csv"
    
    # Read metadata
    print("Reading HAM10000 metadata...")
    df = pd.read_csv(metadata_path)
    
    # Create destination directory
    dest_dir = Path("dataset/train")
    
    # Class mapping from HAM10000
    ham_classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    
    # Create class directories if they don't exist
    for cls in ham_classes:
        (dest_dir / cls).mkdir(exist_ok=True)
        print(f"Created directory: {dest_dir / cls}")
    
    # Copy images to appropriate class folders
    print("\nOrganizing images...")
    copied_count = 0
    
    for idx, row in df.iterrows():
        image_id = row['image_id']
        dx_class = row['dx']  # The diagnosis class
        
        # Find the image in either part directory
        image_path = None
        for part_dir in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
            potential_path = archive_dir / part_dir / f"{image_id}.jpg"
            if potential_path.exists():
                image_path = potential_path
                break
        
        if image_path and dx_class in ham_classes:
            dest_path = dest_dir / dx_class / f"{image_id}.jpg"
            if not dest_path.exists():
                shutil.copy2(image_path, dest_path)
                copied_count += 1
                
                if copied_count % 1000 == 0:
                    print(f"Copied {copied_count} images...")
    
    print(f"\nTotal images organized: {copied_count}")
    print("Done! HAM10000 images are now organized in dataset/train/")
    
    # Print class distribution
    print("\nClass distribution:")
    for cls in ham_classes:
        count = len(list((dest_dir / cls).glob("*.jpg")))
        print(f"  {cls}: {count} images")

if __name__ == "__main__":
    organize_ham10000()





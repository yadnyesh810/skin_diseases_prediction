import os, random, shutil
from pathlib import Path
import argparse
import csv

# Where your raw images are
SRC = Path("dataset_raw")
# Where we’ll create new organized folders
DST = Path("dataset")
TRAIN_RATIO = 0.8  # 80% images for training

HAM_DIR = SRC / "archive"
PARTS = [HAM_DIR / "HAM10000_images_part_1", HAM_DIR / "HAM10000_images_part_2"]
META = HAM_DIR / "HAM10000_metadata.csv"


def extract_ham10000():
    if not META.exists():
        print("HAM10000 CSV not found.")
        return
    class_counts = {}  # extracted count per class
    skipped_counts = {}  # skipped (already existed) per class
    total = 0
    skipped_total = 0
    with open(META, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            cls = row['dx']
            image_id = row['image_id'] + ".jpg"
            src_img = None
            for part in PARTS:
                path = part / image_id
                if path.exists():
                    src_img = path
                    break
            if src_img is None:
                print(f"Image {image_id} not found.")
                continue
            out_dir = SRC / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / image_id
            if not out_path.exists():  # Don't overwrite
                shutil.copy(src_img, out_path)
                class_counts[cls] = class_counts.get(cls, 0) + 1
                total += 1
            else:
                skipped_counts[cls] = skipped_counts.get(cls, 0) + 1
                skipped_total += 1
    print("\nFinished extracting HAM10000 images to dataset_raw/<class>.\n")
    print("Summary (Images Extracted from HAM10000):")
    print(f"{'Class':12} | {'Extracted':9} | {'Skipped (Exists)':16}")
    print("-" * 43)
    for cls in sorted(set(class_counts) | set(skipped_counts)):
        extracted = class_counts.get(cls, 0)
        skipped = skipped_counts.get(cls, 0)
        print(f"{cls:12} | {extracted:9} | {skipped:16}")
    print("-" * 43)
    print(f"TOTAL{'':9} | {total:9} | {skipped_total:16}\n")


def split_dataset():
    for cls in os.listdir(SRC):
        src_folder = SRC / cls
        if not src_folder.is_dir():
            continue
        files = list(src_folder.glob("*"))
        random.shuffle(files)
        n_train = int(len(files) * TRAIN_RATIO)

        train_files = files[:n_train]
        val_files = files[n_train:]

        # Create destination folders
        (DST / "train" / cls).mkdir(parents=True, exist_ok=True)
        (DST / "val" / cls).mkdir(parents=True, exist_ok=True)

        # Copy files
        for f in train_files:
            shutil.copy(f, DST / "train" / cls / f.name)
        for f in val_files:
            shutil.copy(f, DST / "val" / cls / f.name)

        print(f"{cls}: {len(train_files)} train, {len(val_files)} val")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset and/or extract HAM10000.")
    parser.add_argument("--extract-ham10000", action="store_true", help="Extract HAM10000 from archive to class folders in dataset_raw")
    args = parser.parse_args()
    if args.extract_ham10000:
        extract_ham10000()
    else:
        split_dataset()

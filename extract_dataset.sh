#!/bin/bash
# run: bash extract_dataset.sh
ZIP_PATH="/mnt/data/archive (2).zip"
TARGET="dataset"
mkdir -p "$TARGET"
unzip -q "$ZIP_PATH" -d "$TARGET"
echo "Extracted to $TARGET/"

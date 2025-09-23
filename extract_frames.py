#!/usr/bin/env python3
import os
import shutil
from pathlib import Path

# Source and target directories
source_dir = "/workspace/data/Cholec80_CVS_test/test/02"
target_dir = "/workspace/data/Cholec80_CVS/test"

# Video ID for renaming (using 02 as video ID)
video_id = "02"

# Create target directory if it doesn't exist
os.makedirs(target_dir, exist_ok=True)

# Get all jpg files from source directory
source_path = Path(source_dir)
jpg_files = sorted(source_path.glob("*.jpg"))

print(f"Found {len(jpg_files)} files in {source_dir}")
print(f"Target directory: {target_dir}")

# Copy and rename files
for i, jpg_file in enumerate(jpg_files):
    # Extract frame number from filename (remove leading zeros and .jpg)
    frame_num = int(jpg_file.stem)
    
    # Create new filename in format: videoID_frameNumber.jpg
    new_filename = f"{video_id}_{frame_num}.jpg"
    
    # Full paths
    source_file = jpg_file
    target_file = Path(target_dir) / new_filename
    
    # Copy file
    shutil.copy2(source_file, target_file)
    
    if i % 50 == 0:  # Progress update every 50 files
        print(f"Processed {i+1}/{len(jpg_files)}: {jpg_file.name} -> {new_filename}")

print(f"\nCompleted! Copied {len(jpg_files)} files to {target_dir}")
print(f"Files renamed from format 'video-id_frame-no.jpg' to '{video_id}_<frameNumber>.jpg'")
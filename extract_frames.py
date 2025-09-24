#!/usr/bin/env python3
import os
import shutil
from pathlib import Path

# Source and target directories
base_source_dir = "/workspace/data/Cholec80_CVS_test/test"
target_dir = "/workspace/data/Cholec80_CVS/test"

# Create target directory if it doesn't exist
os.makedirs(target_dir, exist_ok=True)

# Get all video directories (should be numbered 01 to 80)
base_source_path = Path(base_source_dir)
video_dirs = sorted([d for d in base_source_path.iterdir() if d.is_dir()])

print(f"Found {len(video_dirs)} video directories in {base_source_dir}")
print(f"Target directory: {target_dir}")

total_files_processed = 0

# Process each video directory
for video_dir in video_dirs:
    video_id = video_dir.name  # This should be '01', '02', '03', etc.
    
    print(f"\nProcessing video {video_id}...")
    
    # Get all jpg files from this video directory
    jpg_files = sorted(video_dir.glob("*.jpg"))
    
    if not jpg_files:
        print(f"  No JPG files found in {video_dir}")
        continue
    
    print(f"  Found {len(jpg_files)} frames in video {video_id}")
    
    # Copy and rename files for this video
    for i, jpg_file in enumerate(jpg_files):
        # Extract frame number from filename (remove leading zeros and .jpg)
        frame_num = int(jpg_file.stem)
        
        # Create new filename in endoscapes format: videoID_frameNumber.jpg
        new_filename = f"{video_id}_{frame_num}.jpg"
        
        # Full paths
        source_file = jpg_file
        target_file = Path(target_dir) / new_filename
        
        # Copy file
        shutil.copy2(source_file, target_file)
        
        if i % 100 == 0:  # Progress update every 100 files
            print(f"    Processed {i+1}/{len(jpg_files)}: {jpg_file.name} -> {new_filename}")
    
    total_files_processed += len(jpg_files)
    print(f"  Completed video {video_id}: {len(jpg_files)} frames extracted")

print(f"\n=== EXTRACTION COMPLETE ===")
print(f"Processed {len(video_dirs)} videos")
print(f"Total frames extracted: {total_files_processed}")
print(f"All files saved to: {target_dir}")
print(f"Format: videoID_frameNumber.jpg (e.g., '01_0.jpg', '02_1257.jpg')")
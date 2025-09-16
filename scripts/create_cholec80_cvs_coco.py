#!/usr/bin/env python3
"""
Convert Cholec80 CVS temporal data to COCO format with dummy bounding boxes.
This script creates a COCO-style JSON file for CVS scoring without actual object detection.
Combined logic from both scripts for proper CVS data extraction.
"""

import pandas as pd
import json
import os
import numpy as np
from pathlib import Path

def create_cholec80_cvs_coco(csv_path, video_frames_dir, output_path, split='test'):
    """
    Convert Cholec80 CVS data to COCO format with dummy bounding boxes.
    
    Args:
        csv_path: Path to cholec80_CVS.csv
        video_frames_dir: Directory containing video frame folders (01/, 02/, etc.)
        output_path: Output path for COCO JSON file
        split: Data split name ('train', 'val', 'test')
    """
    
    # Read CSV data
    df = pd.read_csv(csv_path)
    print(f"Loaded CSV with {len(df)} rows")
    
    # COCO structure
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "dummy_object", "supercategory": "surgical"}
        ]
    }
    
    img_id = 1
    ann_id = 1
    
    # Use 1 FPS like in the working script
    FPS = 1
    
    # Process each row in the CSV
    for idx, row in df.iterrows():
        video_id = int(row['video'])
        
        # Calculate frame range using FPS=1 (like in csv_to_cholec80_ds_json.py)
        start_frame = int(row['initial_minute']) * 60 * FPS + int(row['initial_second']) * FPS
        end_frame = int(row['final_minute']) * 60 * FPS + int(row['final_second']) * FPS
        
        # CVS scores - use the same extraction as csv_to_cholec80_ds_json.py
        two_structures = float(row.get('two_structures', 0))
        cystic_plate = float(row.get('cystic_plate', 0))
        hepatocystic_triangle = float(row.get('hepatocystic_triangle', 0))
        total_score = int(row.get('Total', 0))
        
        # Debug output for first few rows
        if idx < 5:
            print(f"Row {idx}: Video {video_id}, Frame range {start_frame}-{end_frame}")
            print(f"  CVS scores: two_structures={two_structures}, cystic_plate={cystic_plate}, hepatocystic_triangle={hepatocystic_triangle}, total={total_score}")
        
        # Skip if invalid range
        if end_frame < start_frame:
            print(f"  Warning: Invalid frame range for row {idx}, skipping")
            continue
        
        # Create DS label as list (like in csv_to_cholec80_ds_json.py)
        ds_label = [two_structures, cystic_plate, hepatocystic_triangle]
        
        # Find video frames directory - use 2-digit padding
        video_dir = Path(video_frames_dir) / f"{video_id:02d}"
        
        if not video_dir.exists():
            if idx < 5:  # Only show warning for first few rows to avoid spam
                print(f"Warning: Video directory {video_dir} not found, skipping")
            continue
        
        # Process each frame in the range
        for frame_idx in range(start_frame, end_frame + 1):
            # Use 8-digit padding for frame files (like csv_to_cholec80_ds_json.py)
            frame_filename = f"{frame_idx:08d}.jpg"
            frame_path = video_dir / frame_filename
            
            # Check if the frame file exists
            if not frame_path.exists():
                continue
                
            # Debug output for first few matches
            if idx < 3 and img_id <= 5:
                print(f"  Frame {frame_idx} in range {start_frame}-{end_frame} for video {video_id}")
                print(f"    Using CVS scores: {ds_label}")
            
            # Get image dimensions
            img_width, img_height = 854, 480
            
            # Image entry
            img_entry = {
                "id": img_id,
                "width": img_width,
                "height": img_height,
                "file_name": f"{video_id:02d}/{frame_filename}",
                "video_id": video_id,
                "frame_id": frame_idx,
                "ds": ds_label,  # DS classification label as list
                "is_det_keyframe": False,  # Like in csv_to_cholec80_ds_json.py
                "is_ds_keyframe": True,   # Like in csv_to_cholec80_ds_json.py
                "cvs_components": {
                    "two_structures": two_structures,
                    "cystic_plate": cystic_plate,
                    "hepatocystic_triangle": hepatocystic_triangle,
                    "total": total_score
                }
            }
            coco_data["images"].append(img_entry)
            
            # Create dummy bounding box annotation
            # This is required for the pipeline but won't affect DS evaluation
            bbox_x, bbox_y = img_width * 0.25, img_height * 0.25
            bbox_w, bbox_h = img_width * 0.5, img_height * 0.5
            
            ann_entry = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [bbox_x, bbox_y, bbox_w, bbox_h],
                "area": bbox_w * bbox_h,
                "iscrowd": 0,
                "segmentation": [[
                    bbox_x, bbox_y,
                    bbox_x + bbox_w, bbox_y,
                    bbox_x + bbox_w, bbox_y + bbox_h,
                    bbox_x, bbox_y + bbox_h
                ]]
            }
            coco_data["annotations"].append(ann_entry)
            
            img_id += 1
            ann_id += 1
    
    # Save COCO JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"Created COCO file with {len(coco_data['images'])} images and {len(coco_data['annotations'])} annotations")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    # Configuration
    csv_path = "/workspace/data/Cholec80/cholec80_CVS.csv"
    video_frames_dir = "/workspace/data/Cholec80_CVS_test/test"  # Update this path
    output_path = "/workspace/data/Cholec80_CVS_test/test/annotation_coco.json"

    # Create the annotation file
    create_cholec80_cvs_coco(csv_path, video_frames_dir, output_path)
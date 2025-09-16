#!/usr/bin/env python3
"""
Quick subset testing for CVS dataset - processes only first N frames for faster iteration
"""

import json
import sys
import os

def create_subset_annotation(input_file, output_file, max_frames=1000):
    """Create a subset of the CVS annotation file with only first N frames"""
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Keep only first max_frames images and their corresponding annotations
    data['images'] = data['images'][:max_frames]
    image_ids = {img['id'] for img in data['images']}
    
    # Filter annotations to match subset images
    data['annotations'] = [ann for ann in data['annotations'] if ann['image_id'] in image_ids]
    
    with open(output_file, 'w') as f:
        json.dump(data, f)
    
    print(f"Created subset with {len(data['images'])} images and {len(data['annotations'])} annotations")
    print(f"Subset file: {output_file}")

if __name__ == "__main__":
    input_file = "data/Cholec80_CVS_test/test/annotation_ds_coco.json"
    output_file = "data/Cholec80_CVS_test/test/annotation_ds_coco_subset.json"
    
    # Default to 1000 frames (~2-3 minutes instead of 22 minutes)
    max_frames = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    
    create_subset_annotation(input_file, output_file, max_frames)
    
    print(f"\nTo test on subset:")
    print(f"python evaluate_endoscapes.py {output_file} configs/temporal_models/surg_lg_r50_cvs.py weights/endoscapes_lgd_r50.pth --eval-options task_type=multiclass")
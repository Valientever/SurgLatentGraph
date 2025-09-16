#!/usr/bin/env python3
"""Quick subset evaluation for faster testing"""

import json
import sys
import os

def create_subset_annotation(input_file, output_file, subset_size=1000):
    """Create a subset of the annotation file for faster testing"""
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Take first N images and their corresponding annotations
    subset_images = data['images'][:subset_size]
    subset_image_ids = {img['id'] for img in subset_images}
    
    # Filter annotations for these images
    subset_annotations = [ann for ann in data['annotations'] 
                         if ann['image_id'] in subset_image_ids]
    
    # Create subset data
    subset_data = {
        'images': subset_images,
        'annotations': subset_annotations,
        'categories': data['categories']
    }
    
    with open(output_file, 'w') as f:
        json.dump(subset_data, f, indent=2)
    
    print(f"Created subset with {len(subset_images)} images and {len(subset_annotations)} annotations")
    print(f"Saved to: {output_file}")

if __name__ == "__main__":
    # Default to 1000 frames (should take ~1-2 minutes instead of 21)
    subset_size = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    
    input_file = "data/Cholec80_CVS_test/test/annotation_ds_coco.json"
    output_file = f"data/Cholec80_CVS_test/test/annotation_ds_coco_subset_{subset_size}.json"
    
    create_subset_annotation(input_file, output_file, subset_size)
    
    print(f"\nNow run:")
    print(f"python evaluate_endoscapes.py {output_file} configs/temporal_models/surg_lg_r50_cvs.py weights/endoscapes_lgd_r50.pth --eval-options task_type=multiclass")
#!/usr/bin/env python3
"""
Fix DS normalization in annotation file.
Normalizes DS values from [0,1,2] range to [0,1] range for multilabel compatibility.
"""

import json
import sys
from pathlib import Path

def normalize_ds_values(annotation_file_path):
    """
    Normalize DS values in annotation file from [0,1,2] to [0,1] range.
    
    Args:
        annotation_file_path (str): Path to the annotation JSON file
    """
    print(f"Loading annotation file: {annotation_file_path}")
    
    # Load the JSON file
    with open(annotation_file_path, 'r') as f:
        data = json.load(f)
    
    # Track statistics
    total_images = len(data['images'])
    images_with_ds = 0
    ds_values_before = []
    ds_values_after = []
    
    print(f"Processing {total_images} images...")
    
    # Process each image
    for img in data['images']:
        if 'ds' in img and img['ds'] is not None:
            images_with_ds += 1
            
            # Store original values for statistics
            original_ds = img['ds'].copy()
            ds_values_before.extend(original_ds)
            
            # Normalize DS values: divide by 2 to convert [0,1,2] -> [0,0.5,1]
            normalized_ds = [x / 2.0 for x in original_ds]
            img['ds'] = normalized_ds
            
            # Store normalized values for statistics
            ds_values_after.extend(normalized_ds)
    
    # Print statistics
    print(f"\nStatistics:")
    print(f"  Total images: {total_images}")
    print(f"  Images with DS annotations: {images_with_ds}")
    
    if ds_values_before:
        print(f"\nBefore normalization:")
        print(f"  DS range: [{min(ds_values_before):.1f}, {max(ds_values_before):.1f}]")
        print(f"  Unique values: {sorted(set(ds_values_before))}")
        
        print(f"\nAfter normalization:")
        print(f"  DS range: [{min(ds_values_after):.3f}, {max(ds_values_after):.3f}]")
        print(f"  Unique values: {sorted(set(ds_values_after))}")
    
    # Save the modified file
    print(f"\nSaving normalized annotation file...")
    with open(annotation_file_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✅ Successfully normalized DS values in {annotation_file_path}")
    return True

def main():
    annotation_file = "/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test/annotation_ds_coco.json"
    
    if not Path(annotation_file).exists():
        print(f"❌ Error: Annotation file not found: {annotation_file}")
        sys.exit(1)
    
    try:
        normalize_ds_values(annotation_file)
        print("\n🎉 DS normalization completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during normalization: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
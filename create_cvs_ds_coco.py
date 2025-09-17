#!/usr/bin/env python3
"""
create_cvs_ds_coco.py

Creates DS COCO annotation files from existing CVS COCO annotations.
The DS (Deep Surgery) format includes weighted annotations and is required by the LGDetector model.

This script:
1. Reads existing CVS COCO annotation files
2. Calculates DS weights based on CVS score distributions  
3. Adds DS metadata and weights to create DS COCO format
4. Generates annotation_ds_coco.json files for train/val/test splits

Usage:
    python3 create_cvs_ds_coco.py
"""

import json
import os
import numpy as np
from collections import Counter
from pathlib import Path

def calculate_cvs_weights(images_data):
    """Calculate class weights based on CVS score distribution"""
    # Count CVS patterns across all images
    cvs_patterns = []
    
    for img in images_data:
        if 'ds' in img:  # CVS scores are stored in 'ds' field
            # Convert to tuple for counting
            pattern = tuple(img['ds'])
            cvs_patterns.append(pattern)
    
    # Count pattern frequencies
    pattern_counts = Counter(cvs_patterns)
    total_images = len(cvs_patterns)
    
    print(f"Found {len(pattern_counts)} unique CVS patterns in {total_images} images:")
    for pattern, count in sorted(pattern_counts.items()):
        print(f"  {pattern}: {count} images ({count/total_images*100:.1f}%)")
    
    # Calculate weights for 3 CVS components: [hepatocystic_triangle, cystic_plate, two_structures]
    component_counts = [0, 0, 0]
    
    for pattern in cvs_patterns:
        for i, score in enumerate(pattern):
            if score > 0:  # Non-zero CVS score
                component_counts[i] += 1
    
    # Calculate inverse frequency weights
    weights = []
    for i, count in enumerate(component_counts):
        if count > 0:
            weight = total_images / (3.0 * count)  # 3 components
        else:
            weight = 1.0
        weights.append(weight)
    
    print(f"\nCVS component frequencies:")
    component_names = ['hepatocystic_triangle', 'cystic_plate', 'two_structures']
    for i, (name, count, weight) in enumerate(zip(component_names, component_counts, weights)):
        print(f"  {name}: {count}/{total_images} ({count/total_images*100:.1f}%) -> weight: {weight:.3f}")
    
    return weights

def convert_to_ds_coco(input_file, output_file):
    """Convert CVS COCO file to DS COCO format"""
    print(f"\nConverting {input_file} -> {output_file}")
    
    # Load existing CVS COCO file
    with open(input_file, 'r') as f:
        coco_data = json.load(f)
    
    # Calculate weights based on CVS distribution
    ds_weights = calculate_cvs_weights(coco_data['images'])
    
    # Add DS weights to the COCO data
    coco_data['ds_weights'] = ds_weights
    
    # Update description to indicate DS format
    if 'info' in coco_data:
        coco_data['info']['description'] = coco_data['info']['description'].replace(
            'Cholec80 CVS Dataset', 'Cholec80 CVS Dataset - DS Format'
        )
    
    # Verify all images have CVS scores
    images_with_cvs = sum(1 for img in coco_data['images'] if 'ds' in img)
    total_images = len(coco_data['images'])
    print(f"  Images with CVS scores: {images_with_cvs}/{total_images}")
    
    # Save DS COCO file with explicit error handling
    try:
        with open(output_file, 'w') as f:
            json.dump(coco_data, f, indent=2)
            f.flush()  # Ensure data is written
            os.fsync(f.fileno())  # Force sync to disk
        
        # Verify the file was written correctly
        with open(output_file, 'r') as f:
            json.load(f)  # This will fail if JSON is incomplete
        
        print(f"  Saved DS COCO file: {output_file}")
        print(f"  File size: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
    except Exception as e:
        print(f"  ERROR saving {output_file}: {e}")
        # Remove incomplete file
        if os.path.exists(output_file):
            os.remove(output_file)
        raise

def main():
    # Base directory for CVS dataset
    base_dir = Path("/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test")
    
    # Process test split (and create copies for train/val if needed)
    input_file = base_dir / "test" / "annotation_coco.json"
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        return
    
    # Create DS annotation for test
    output_file = base_dir / "test" / "annotation_ds_coco.json"
    convert_to_ds_coco(input_file, output_file)
    
    # Create train and val directories and copy DS annotations (required by model config)
    for split in ['train', 'val']:
        split_dir = base_dir / split
        split_dir.mkdir(exist_ok=True)
        
        # Copy the DS annotation file
        split_output = split_dir / "annotation_ds_coco.json"
        print(f"\nCopying DS annotation for {split} split...")
        
        with open(output_file, 'r') as f:
            ds_data = json.load(f)
        
        # Update description for the split
        if 'info' in ds_data:
            ds_data['info']['description'] = ds_data['info']['description'].replace(
                'DS Format', f'DS Format - {split.title()} Split (Copy of Test)'
            )
        
        # Save with explicit error handling
        try:
            with open(split_output, 'w') as f:
                json.dump(ds_data, f, indent=2)
                f.flush()  # Ensure data is written
                os.fsync(f.fileno())  # Force sync to disk
            
            # Verify the file was written correctly
            with open(split_output, 'r') as f:
                json.load(f)  # This will fail if JSON is incomplete
            
            print(f"  Created: {split_output}")
            
        except Exception as e:
            print(f"  ERROR creating {split_output}: {e}")
            # Remove incomplete file
            if os.path.exists(split_output):
                os.remove(split_output)
            raise
    
    print("\n✅ DS COCO files generation complete!")
    print("\nGenerated files:")
    for split in ['train', 'val', 'test']:
        output_file = base_dir / split / "annotation_ds_coco.json"
        if output_file.exists():
            print(f"  {output_file}")

if __name__ == "__main__":
    main()
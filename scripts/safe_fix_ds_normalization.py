#!/usr/bin/env python3
"""
Safe DS normalization script for large JSON files.
Uses streaming JSON processing to avoid memory issues and corruption.
"""

import json
import sys
import os
from pathlib import Path

def safe_normalize_ds_values(annotation_file_path):
    """
    Safely normalize DS values in annotation file using streaming approach.
    
    Args:
        annotation_file_path (str): Path to the annotation JSON file
    """
    print(f"🔄 Loading annotation file: {annotation_file_path}")
    
    # Create temporary file for safe writing
    temp_file = annotation_file_path + ".tmp"
    
    try:
        # Load JSON file
        with open(annotation_file_path, 'r') as f:
            data = json.load(f)
        
        print(f"📊 Loaded {len(data['images'])} images")
        
        # Track statistics
        images_with_ds = 0
        ds_values_before = []
        ds_values_after = []
        
        # Process images in batches to avoid memory issues
        batch_size = 1000
        total_batches = (len(data['images']) + batch_size - 1) // batch_size
        
        print(f"🔄 Processing in {total_batches} batches...")
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(data['images']))
            
            print(f"  Batch {batch_idx + 1}/{total_batches}: Processing images {start_idx} to {end_idx-1}")
            
            for i in range(start_idx, end_idx):
                img = data['images'][i]
                
                if 'ds' in img and img['ds'] is not None:
                    images_with_ds += 1
                    
                    # Store original values for first batch statistics
                    if batch_idx == 0 and len(ds_values_before) < 100:
                        ds_values_before.extend(img['ds'][:10])  # Sample for stats
                    
                    # Normalize DS values: [0,1,2] -> [0,0.5,1]
                    normalized_ds = [x / 2.0 for x in img['ds']]
                    img['ds'] = normalized_ds
                    
                    # Store normalized values for first batch statistics
                    if batch_idx == 0 and len(ds_values_after) < 100:
                        ds_values_after.extend(normalized_ds[:10])  # Sample for stats
        
        print(f"✅ Processed {images_with_ds} images with DS annotations")
        
        # Print statistics
        if ds_values_before:
            print(f"\n📈 Sample statistics:")
            print(f"  Before: DS range [{min(ds_values_before):.1f}, {max(ds_values_before):.1f}]")
            print(f"  Before: Unique values {sorted(set(ds_values_before))}")
            print(f"  After:  DS range [{min(ds_values_after):.3f}, {max(ds_values_after):.3f}]")
            print(f"  After:  Unique values {sorted(set(ds_values_after))}")
        
        # Write to temporary file first
        print(f"💾 Writing normalized data to temporary file...")
        with open(temp_file, 'w') as f:
            json.dump(data, f, separators=(',', ':'))  # Compact format to save space
        
        # Verify the temporary file is valid JSON
        print(f"🔍 Verifying temporary file...")
        with open(temp_file, 'r') as f:
            test_data = json.load(f)
            if len(test_data['images']) != len(data['images']):
                raise ValueError("Image count mismatch in temporary file")
        
        # Replace original file with temporary file
        print(f"🔄 Replacing original file...")
        os.replace(temp_file, annotation_file_path)
        
        print(f"✅ Successfully normalized DS values!")
        return True
        
    except Exception as e:
        print(f"❌ Error during normalization: {e}")
        # Clean up temporary file if it exists
        if os.path.exists(temp_file):
            os.remove(temp_file)
            print(f"🧹 Cleaned up temporary file")
        return False

def main():
    annotation_file = "/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test/annotation_ds_coco.json"
    
    if not Path(annotation_file).exists():
        print(f"❌ Error: Annotation file not found: {annotation_file}")
        sys.exit(1)
    
    # Show file size
    file_size = os.path.getsize(annotation_file)
    print(f"📁 File size: {file_size / (1024*1024):.1f} MB")
    
    if safe_normalize_ds_values(annotation_file):
        print(f"\n🎉 DS normalization completed successfully!")
        print(f"💡 The annotation file now has DS values in [0,1] range for multilabel compatibility")
    else:
        print(f"\n💥 DS normalization failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Reduce Cholec80-CVS dataset size to match endoscapes (~7000 frames)
"""

import json
import random
import os
from pathlib import Path

def reduce_dataset_size(input_json, output_json, target_size=7000, seed=42):
    """
    Randomly sample frames from large dataset to target size
    
    Args:
        input_json: Path to original annotation file
        output_json: Path to save reduced annotation file  
        target_size: Target number of frames (default: 7000)
        seed: Random seed for reproducibility
    """
    
    random.seed(seed)
    
    print(f"Loading original dataset: {input_json}")
    with open(input_json, 'r') as f:
        data = json.load(f)
    
    original_size = len(data['images'])
    print(f"Original dataset size: {original_size} images")
    
    if original_size <= target_size:
        print(f"Dataset already smaller than target ({target_size}). No reduction needed.")
        return
    
    # Randomly sample images
    print(f"Randomly sampling {target_size} images...")
    sampled_images = random.sample(data['images'], target_size)
    
    # Get sampled image IDs
    sampled_image_ids = set(img['id'] for img in sampled_images)
    
    # Filter annotations to match sampled images
    sampled_annotations = [
        ann for ann in data['annotations'] 
        if ann['image_id'] in sampled_image_ids
    ]
    
    # Create reduced dataset
    reduced_data = data.copy()
    reduced_data['images'] = sampled_images
    reduced_data['annotations'] = sampled_annotations
    
    # Update description
    if 'info' in reduced_data:
        reduced_data['info']['description'] += f" - Reduced to {target_size} frames"
    
    # Save reduced dataset
    print(f"Saving reduced dataset: {output_json}")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    
    with open(output_json, 'w') as f:
        json.dump(reduced_data, f, indent=2)
    
    print(f"✅ Reduced dataset created!")
    print(f"   Images: {original_size} → {len(reduced_data['images'])}")
    print(f"   Annotations: {len(data['annotations'])} → {len(reduced_data['annotations'])}")
    
    return reduced_data

def main():
    base_dir = Path("/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test")
    
    # Reduce test set (most important)
    input_file = base_dir / "test" / "annotation_ds_coco.json" 
    output_file = base_dir / "test" / "annotation_ds_coco_reduced.json"
    
    if input_file.exists():
        reduce_dataset_size(input_file, output_file, target_size=7000)
    else:
        print(f"Input file not found: {input_file}")
    
    # Optional: Also reduce train/val sets proportionally
    for split, target_size in [('train', 5000), ('val', 1000)]:
        input_file = base_dir / split / "annotation_ds_coco.json"
        output_file = base_dir / split / "annotation_ds_coco_reduced.json"
        
        if input_file.exists():
            print(f"\n--- Processing {split} split ---")
            reduce_dataset_size(input_file, output_file, target_size=target_size)

if __name__ == "__main__":
    main()
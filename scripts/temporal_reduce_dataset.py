#!/usr/bin/env python3
"""
Intelligent temporal sampling for Cholec80-CVS to preserve surgical procedure coverage
"""

import json
import os
import random
from pathlib import Path
from collections import defaultdict

def temporal_reduce_dataset(input_json, output_json, target_size=7000, seed=42):
    """
    Sample frames with better temporal and video coverage
    Uses deterministic temporal sampling (not random)
    """
    
    # Set random seed for any potential randomization (though not used in current implementation)
    random.seed(seed)
    
    print(f"Loading original dataset: {input_json}")
    with open(input_json, 'r') as f:
        data = json.load(f)
    
    original_size = len(data['images'])
    print(f"Original dataset size: {original_size} images")
    
    if original_size <= target_size:
        print(f"Dataset already smaller than target ({target_size}). No reduction needed.")
        return
    
    # Group images by video
    video_groups = defaultdict(list)
    for img in data['images']:
        if 'video_id' in img:
            video_id = img['video_id']
        else:
            # Extract video ID from filename (format: "41_frame.jpg")
            filename = img['file_name']
            if '_' in filename:
                video_id = int(filename.split('_')[0])
            else:
                video_id = 0  # Default fallback
        
        video_groups[video_id].append(img)
    
    print(f"Found {len(video_groups)} videos")
    
    # Calculate frames per video for even distribution
    frames_per_video = target_size // len(video_groups)
    remaining_frames = target_size % len(video_groups)
    
    print(f"Target: {frames_per_video} frames per video, {remaining_frames} extra frames")
    
    # Sample frames from each video
    sampled_images = []
    
    for video_id, images in video_groups.items():
        video_target = frames_per_video
        if remaining_frames > 0:
            video_target += 1
            remaining_frames -= 1
        
        # If video has fewer frames than target, take all
        if len(images) <= video_target:
            sampled_images.extend(images)
            print(f"  Video {video_id}: {len(images)} frames (all)")
        else:
            # Evenly sample across the video duration
            step = len(images) // video_target
            sampled = images[::step][:video_target]
            sampled_images.extend(sampled)
            print(f"  Video {video_id}: {len(sampled)} frames (every {step}th frame)")
    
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
    
    # Preserve ds_weights if they exist (critical for metric calculations)
    if 'ds_weights' in data:
        reduced_data['ds_weights'] = data['ds_weights']
    
    # Update description
    if 'info' in reduced_data:
        reduced_data['info']['description'] += f" - Temporally reduced to {len(sampled_images)} frames"
    
    # Save reduced dataset
    print(f"Saving reduced dataset: {output_json}")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    
    with open(output_json, 'w') as f:
        json.dump(reduced_data, f, indent=2)
    
    print(f"✅ Temporally reduced dataset created!")
    print(f"   Images: {original_size} → {len(reduced_data['images'])}")
    print(f"   Annotations: {len(data['annotations'])} → {len(reduced_data['annotations'])}")
    
    # Show CVS annotation coverage
    cvs_frames = sum(1 for img in sampled_images if img.get('ds', [0,0,0]) != [0,0,0])
    print(f"   CVS annotated frames: {cvs_frames} ({cvs_frames/len(sampled_images)*100:.1f}%)")

def main():
    base_dir = Path("/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test")
    
    # Process test set with temporal sampling
    input_file = base_dir / "test" / "annotation_ds_coco.json" 
    output_file = base_dir / "test" / "annotation_ds_coco_temporal.json"
    
    if input_file.exists():
        temporal_reduce_dataset(input_file, output_file, target_size=7000)
    else:
        print(f"Input file not found: {input_file}")

if __name__ == "__main__":
    main()
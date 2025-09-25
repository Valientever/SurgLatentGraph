#!/usr/bin/env python3
"""
Intelligent temporal sampling for Cholec80-CVS to preserve surgical procedure coverage
"""

import json
import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

def temporal_reduce_dataset(input_json, output_json, image_dir, output_image_dir=None, target_size=7000, seed=42, copy_images=True, fixed_step=5):
    #fixed_step = None / 5
    """
    Sample frames with better temporal and video coverage
    Uses deterministic temporal sampling (not random)
    Also copies/moves corresponding image files
    
    Args:
        input_json: Path to original annotation file
        output_json: Path to save reduced annotations
        image_dir: Directory containing original images
        output_image_dir: Directory to copy selected images (if None, creates 'temporal' subfolder)
        target_size: Target number of frames (ignored if fixed_step is set)
        seed: Random seed
        copy_images: Whether to copy image files (True) or just create annotation file (False)
        fixed_step: If set, use this fixed sampling rate (e.g., 5 = every 5th frame)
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
    
    # Sort frames within each video by frame_id for proper temporal order
    for video_id in video_groups:
        video_groups[video_id].sort(key=lambda x: x.get('frame_id', 0))
    
    print(f"Found {len(video_groups)} videos")
    
    # Sample frames from each video
    sampled_images = []
    
    if fixed_step:
        # Fixed sampling rate approach
        print(f"Using fixed sampling rate: every {fixed_step}th frame")
        for video_id, images in video_groups.items():
            # Sample every fixed_step frame
            sampled = images[::fixed_step]
            sampled_images.extend(sampled)
            print(f"  Video {video_id}: {len(sampled)} frames (every {fixed_step}th frame)")
    else:
        # Dynamic sampling approach (original)
        frames_per_video = target_size // len(video_groups)
        remaining_frames = target_size % len(video_groups)
        print(f"Target: {frames_per_video} frames per video, {remaining_frames} extra frames")
        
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
    
    # Get sampled image IDs and reassign chronological IDs
    old_to_new_id_map = {}
    
    # Sort sampled images by video_id and frame_id for consistent ordering
    sampled_images_sorted = sorted(sampled_images, key=lambda x: (x.get('video_id', 0), x.get('frame_id', 0)))
    
    # Reassign chronological IDs starting from 1
    for new_id, img in enumerate(sampled_images_sorted, start=1):
        old_id = img['id']
        old_to_new_id_map[old_id] = new_id
        img['id'] = new_id  # Update image ID to be chronological
    
    # Update sampled_images to use the sorted and renumbered list
    sampled_images = sampled_images_sorted
    
    # Filter annotations and update their image_id references
    sampled_annotations = []
    for ann in data['annotations']:
        old_image_id = ann['image_id']
        if old_image_id in old_to_new_id_map:
            # Create new annotation with updated image_id
            new_ann = ann.copy()
            new_ann['image_id'] = old_to_new_id_map[old_image_id]
            sampled_annotations.append(new_ann)
    
    # Reassign annotation IDs chronologically as well
    for new_ann_id, ann in enumerate(sampled_annotations, start=1):
        ann['id'] = new_ann_id
    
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
    
    # Copy selected image files if requested
    if copy_images:
        if output_image_dir is None:
            output_image_dir = Path(image_dir) / "temporal"
        
        output_image_dir = Path(output_image_dir)
        output_image_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"📁 Copying selected image files to: {output_image_dir}")
        
        copied_count = 0
        failed_count = 0
        
        for img in sampled_images:
            src_path = Path(image_dir) / img['file_name']
            dst_path = output_image_dir / img['file_name']
            
            try:
                if src_path.exists():
                    shutil.copy2(src_path, dst_path)
                    copied_count += 1
                else:
                    print(f"⚠️  Image not found: {src_path}")
                    failed_count += 1
            except Exception as e:
                print(f"❌ Failed to copy {src_path}: {e}")
                failed_count += 1
        
        print(f"📋 Image copying results:")
        print(f"   ✅ Copied: {copied_count} files")
        if failed_count > 0:
            print(f"   ❌ Failed: {failed_count} files")
    
    print(f"✅ Temporally reduced dataset created!")
    print(f"   Images: {original_size} → {len(reduced_data['images'])}")
    print(f"   Annotations: {len(data['annotations'])} → {len(reduced_data['annotations'])}")
    
    # Show CVS annotation coverage
    cvs_frames = sum(1 for img in sampled_images if img.get('ds', [0,0,0]) != [0,0,0])
    print(f"   CVS annotated frames: {cvs_frames} ({cvs_frames/len(sampled_images)*100:.1f}%)")

def main():
    base_dir = Path("/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test")
    
    # Process test set with temporal sampling
    input_file_ds = base_dir / "test" / "annotation_ds_coco.json" 
    output_file_ds = base_dir / "test_temporal" / "annotation_ds_coco.json"  # Save in test/ directory
    
    input_file_coco = base_dir / "test" / "annotation_coco.json"
    output_file_coco = base_dir / "test_temporal" / "annotation_coco.json"   # Save in test/ directory

    image_dir = base_dir / "test"  # Directory containing the image files
    output_image_dir = base_dir / "test_temporal"  # New directory for selected images
    
    if input_file_ds.exists():
        print("=" * 60)
        print("PROCESSING DS_COCO ANNOTATION FILE")
        print("=" * 60)
        # Option 2: Fixed sampling rate - every 5th frame for ~8,000 frames
        temporal_reduce_dataset(
            input_json=input_file_ds, 
            output_json=output_file_ds,
            image_dir=image_dir,
            output_image_dir=output_image_dir,
            fixed_step=5,  # Every 5th frame (40,386 → ~8,077 frames)
            copy_images=True
        )
    else:
        print(f"DS annotation file not found: {input_file_ds}")
    
    if input_file_coco.exists():
        print("\n" + "=" * 60)
        print("PROCESSING COCO ANNOTATION FILE")
        print("=" * 60)
        # Process the standard COCO annotation file with same sampling
        temporal_reduce_dataset(
            input_json=input_file_coco, 
            output_json=output_file_coco,
            image_dir=image_dir,
            output_image_dir=output_image_dir,
            fixed_step=5,  # Every 5th frame - same as DS file
            copy_images=False  # Images already copied from DS processing
        )
    else:
        print(f"COCO annotation file not found: {input_file_coco}")

if __name__ == "__main__":
    main()
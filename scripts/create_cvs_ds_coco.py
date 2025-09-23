#!/usr/bin/env python3
"""
create_cvs_ds_coco.py

Creates DS COCO annotation files from existing CVS COCO annotations.
The DS (Deep Surgery) format includes weighted annotations and is required by the LGDetector model.

This script:
1. Reads existing CVS COCO annotation files
2. Calculates DS weights     print("\n✅ DS COCO files generation complete!")
    print("\nGenerated files:")
    for split in ['train', 'val', 'test']:
        output_file = Path("/workspace/data/Cholec80_CVS") / split / "annotation_ds_coco.json"
        if output_file.exists():
            print(f"  {output_file}")
    
    # Verification: Check that different frames from same video now have different CVS scores
    print("\n🔍 Verification: Checking temporal CVS assignment...")
    with open(Path("/workspace/data/Cholec80_CVS") / "test" / "annotation_ds_coco.json", 'r') as f:
        verification_data = json.load(f)S score distributions  
3. Adds DS metadata and weights to create DS COCO format
4. Generates annotation_ds_coco.json files for train/val/test splits

Usage:
    python3 create_cvs_ds_coco.py
"""

import json
import os
import numpy as np
import csv
from collections import Counter
from pathlib import Path

def load_cvs_temporal_data(csv_file):
    """Load CVS temporal annotations from CSV file"""
    cvs_data = {}
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_id = int(row['video'])
            
            if video_id not in cvs_data:
                cvs_data[video_id] = []
            
            # Convert time to seconds
            start_time = int(row['initial_minute']) * 60 + int(row['initial_second'])
            end_time = int(row['final_minute']) * 60 + int(row['final_second'])
            
            # CVS scores in reordered format: [hepatocystic_triangle, cystic_plate, two_structures]
            # Original CSV order: two_structures, cystic_plate, hepatocystic_triangle
            # We need: hepatocystic_triangle, cystic_plate, two_structures
            cvs_scores = [
                float(row['hepatocystic_triangle']),  # First component
                float(row['cystic_plate']),           # Second component  
                float(row['two_structures'])          # Third component
            ]
            
            cvs_data[video_id].append({
                'start_time': start_time,
                'end_time': end_time,
                'cvs_scores': cvs_scores
            })
    
    # Sort segments by start time for each video
    for video_id in cvs_data:
        cvs_data[video_id].sort(key=lambda x: x['start_time'])
    
    return cvs_data

def get_cvs_score_for_frame(video_id, frame_number, cvs_data):
    """Get CVS score for a specific frame in a video
    
    Key insight: Frame number = seconds (FPS = 1.0)
    So frame 1256 = 1256 seconds = 20:56
    
    Args:
        video_id: Video ID (integer)
        frame_number: Frame number (integer, equals seconds)
        cvs_data: Dictionary of {video_id: [segments]} from load_cvs_temporal_data
    """
    if video_id not in cvs_data:
        return [0.0, 0.0, 0.0]
    
    video_segments = cvs_data[video_id]
    frame_time = frame_number
    
    for segment in video_segments:
        start_time = segment['start_time']
        end_time = segment['end_time']
        
        if start_time <= frame_time <= end_time:
            return segment['cvs_scores']
    
    # If no segment found, return [0, 0, 0]
    return [0.0, 0.0, 0.0]

def calculate_frame_time_from_filename(filename):
    """Calculate frame time in seconds from filename"""
    # Filename format: "01/00000000.jpg" -> video 1, frame 0
    # Assuming 25 FPS as standard for surgical videos
    fps = 25
    
    parts = filename.split('/')
    if len(parts) >= 2:
        video_part = parts[0]
        frame_part = parts[1].split('.')[0]
        
        try:
            frame_number = int(frame_part)
            return frame_number / fps
        except ValueError:
            return 0.0
    
    return 0.0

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

def convert_to_ds_coco(input_file, output_file, cvs_data, target_video_id=2):
    """Convert CVS COCO file to DS COCO format with temporal CVS scores, filtering for specific video"""
    print(f"\nConverting {input_file} -> {output_file}")
    print(f"Filtering for video ID: {target_video_id}")
    
    # Load existing CVS COCO file
    with open(input_file, 'r') as f:
        coco_data = json.load(f)
    
    # Filter images for the target video and update filename format
    print("Filtering images for target video and updating filenames...")
    filtered_images = []
    updated_count = 0
    
    for img in coco_data['images']:
        filename = img['file_name']
        
        # Extract video ID and frame number from filename (e.g., "01/00000000.jpg" or "02/00000000.jpg")
        parts = filename.split('/')
        if len(parts) >= 2:
            try:
                video_id = int(parts[0])
                
                # Only process images from the target video
                if video_id == target_video_id:
                    frame_number = int(parts[1].split('.')[0])  # Frame number = seconds (FPS = 1.0)
                    
                    # Update filename to match our extracted format: "02_0.jpg", "02_1.jpg", etc.
                    new_filename = f"{target_video_id:02d}_{frame_number}.jpg"
                    img['file_name'] = new_filename
                    
                    # Get CVS score for this specific frame
                    cvs_scores = get_cvs_score_for_frame(video_id, frame_number, cvs_data)
                    
                    # Update the image's CVS scores
                    img['ds'] = cvs_scores
                    
                    filtered_images.append(img)
                    updated_count += 1
                    
            except ValueError:
                # Skip images with invalid filename format
                continue
    
    print(f"  Filtered {len(filtered_images)} images from video {target_video_id}")
    print(f"  Updated CVS scores for {updated_count} images")
    
    # Update the images list in COCO data
    coco_data['images'] = filtered_images
    
    # Filter annotations to match the filtered images
    image_ids = set(img['id'] for img in filtered_images)
    filtered_annotations = [ann for ann in coco_data.get('annotations', []) if ann['image_id'] in image_ids]
    coco_data['annotations'] = filtered_annotations
    
    print(f"  Kept {len(filtered_annotations)} annotations matching filtered images")
    
    # Calculate weights based on updated CVS distribution
    ds_weights = calculate_cvs_weights(coco_data['images'])
    
    # Add DS weights to the COCO data
    coco_data['ds_weights'] = ds_weights
    
    # Update description to indicate DS format
    if 'info' in coco_data:
        coco_data['info']['description'] = coco_data['info']['description'].replace(
            'Cholec80 CVS Dataset', 'Cholec80 CVS Dataset - DS Format (Temporal)'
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
    base_dir = Path("/workspace/data/Cholec80_CVS_test")
    
    # Load CVS temporal annotations
    csv_file = Path("/workspace/data/Cholec80_CVS_test/test/cholec80-CVS.csv")
    if not csv_file.exists():
        print(f"Error: CVS CSV file not found: {csv_file}")
        return
    
    print("Loading CVS temporal annotations...")
    cvs_data = load_cvs_temporal_data(csv_file)
    print(f"Loaded CVS data for {len(cvs_data)} videos")
    
    # Show sample CVS data for verification
    for video_id in sorted(cvs_data.keys())[:3]:
        if video_id == 2:
            segments = cvs_data[video_id]
            print(f"  Video {video_id}: {len(segments)} segments")
            for i, seg in enumerate(segments[:2]):  # Show first 2 segments
                print(f"    {seg['start_time']}s-{seg['end_time']}s: {seg['cvs_scores']}")
        else:
            break
    
    # Process test split (and create copies for train/val if needed)
    input_file = base_dir / "test" / "annotation_coco.json"
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        return
    
    # Create DS annotation for test (video 2 only)
    base_dir_2 = Path("/workspace/data/Cholec80_CVS")
    output_file = base_dir_2 / "test" / "annotation_ds_coco.json"
    convert_to_ds_coco(input_file, output_file, cvs_data, target_video_id=2)
    
    # Create train and val directories and copy DS annotations (required by model config)
    for split in ['train', 'val']:
        split_dir = base_dir_2 / split
        split_dir.mkdir(exist_ok=True)
        
        # Copy the DS annotation file
        split_output = split_dir / "annotation_ds_coco.json"
        print(f"\nCopying DS annotation for {split} split...")
        
        with open(output_file, 'r') as f:
            ds_data = json.load(f)
        
        # Update description for the split
        if 'info' in ds_data:
            ds_data['info']['description'] = ds_data['info']['description'].replace(
                'DS Format (Temporal)', f'DS Format (Temporal) - {split.title()} Split (Copy of Test)'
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
        output_file = base_dir_2 / split / "annotation_ds_coco.json"
        if output_file.exists():
            print(f"  {output_file}")
    
    # Verification: Check that different frames from same video now have different CVS scores
    print("\n🔍 Verification: Checking temporal CVS assignment...")
    with open(base_dir / "test" / "annotation_ds_coco.json", 'r') as f:
        verification_data = json.load(f)
    
    video_frames = {}
    for img in verification_data['images'][:100]:  # Check first 100 images
        filename = img['file_name']
        parts = filename.split('/')
        if len(parts) >= 2:
            video_id = parts[0]
            if video_id not in video_frames:
                video_frames[video_id] = []
            video_frames[video_id].append({
                'filename': filename,
                'cvs': img.get('ds', [0,0,0])
            })
    
    for video_id in sorted(video_frames.keys())[:2]:
        frames = video_frames[video_id]
        unique_cvs = set(tuple(frame['cvs']) for frame in frames)
        print(f"  Video {video_id}: {len(frames)} frames, {len(unique_cvs)} unique CVS patterns")
        for cvs_pattern in sorted(unique_cvs):
            count = sum(1 for frame in frames if tuple(frame['cvs']) == cvs_pattern)
            print(f"    {cvs_pattern}: {count} frames")

if __name__ == "__main__":
    main()
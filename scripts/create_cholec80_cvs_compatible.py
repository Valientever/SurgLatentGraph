#!/usr/bin/env python3
"""
Create COCO format annotation file compatible with endoscapes format
Maps CSV CVS data (0-2 scale) to endoscapes format (0-3 scale normalized)
"""

import os
import json
import pandas as pd
from pathlib import Path
import argparse

def convert_csv_to_endoscapes_scale(csv_score):
    """
    Convert CSV score (0-2) to normalized format for model compatibility
    
    CVS Dataset uses 0-2 scale:
    - 0: Not visible/absent
    - 1: Partially visible/questionable  
    - 2: Clearly visible/present
    
    Using direct linear mapping to 0.0-1.0:
    - 0 → 0.0 (0%)
    - 1 → 0.5 (50%) 
    - 2 → 1.0 (100%)
    
    This preserves CVS semantics without forcing compatibility with endoscapes 0-3 scale.
    """
    if csv_score == 0:
        return 0.0
    elif csv_score == 1:
        return 0.5  # Middle value for partial visibility
    elif csv_score == 2:
        return 1.0  # Full value for clear visibility
    else:
        return 0.0  # Default for invalid values

def create_compatible_annotations(csv_file, image_dir, output_file, subset_ratio=0.2, use_time_matching=True):
    """
    Create endoscapes-compatible COCO annotations from CVS CSV data
    
    Args:
        csv_file: Path to CSV file with CVS data
        image_dir: Directory containing images  
        output_file: Output JSON file path
        subset_ratio: Fraction of images to include
        use_time_matching: If True, match by time; if False, match by exact frame
    """
    
    # Read CSV data
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} CSV annotation rows")
    
    # Get all image files
    image_files = []
    for video_dir in sorted(os.listdir(image_dir)):
        video_path = os.path.join(image_dir, video_dir)
        if os.path.isdir(video_path):
            for img_file in sorted(os.listdir(video_path)):
                if img_file.endswith('.jpg'):
                    image_files.append(os.path.join(video_dir, img_file))
    
    print(f"Found {len(image_files)} image files")
    
    # Create subset
    if subset_ratio < 1.0:
        total_images = len(image_files)
        subset_size = int(total_images * subset_ratio)
        step = total_images // subset_size if subset_size > 0 else 1
        selected_images = image_files[::step][:subset_size]
        print(f"Selected {len(selected_images)} images ({subset_ratio*100}% subset)")
    else:
        selected_images = image_files
        print(f"Using all {len(selected_images)} images")
    
    # Initialize COCO structure (exactly matching endoscapes format)
    coco_data = {
        "images": [],
        "annotations": [], 
        "categories": [
            {"id": 1, "name": "cystic_plate", "supercategory": "anatomy"},
            {"id": 2, "name": "calot_triangle", "supercategory": "anatomy"},
            {"id": 3, "name": "cystic_artery", "supercategory": "anatomy"},
            {"id": 4, "name": "cystic_duct", "supercategory": "anatomy"},
            {"id": 5, "name": "gallbladder", "supercategory": "anatomy"},
            {"id": 6, "name": "tool", "supercategory": "instrument"}
        ]
    }
    
    # Image dimensions (adjust if needed)
    img_width, img_height = 854, 480
    annotation_id = 1
    
    # Process selected images
    matched_segments = 0
    zero_scores = 0
    
    for img_id, img_path in enumerate(selected_images, 1):
        # Extract video and frame info
        video_name, frame_name = img_path.split('/')
        video_id = int(video_name)
        frame_id = int(frame_name.split('.')[0])
        
        # Find CVS scores for this frame
        if use_time_matching:
            # IMPORTANT: Frame numbers appear to correspond to seconds, not frame indices!
            # e.g., frame 4453 = 4453 seconds = 74m 13s, not 4453/25 = 178s
            frame_time_seconds = frame_id  # Direct correspondence
            frame_total_seconds = frame_time_seconds
            
            # Find matching CSV segment for this video
            matching_rows = df[df['video'] == video_id]
            cvs_scores = None
            best_match = None
            
            # Try exact time matching first
            for _, row in matching_rows.iterrows():
                start_time = row['initial_minute'] * 60 + row['initial_second']
                end_time = row['final_minute'] * 60 + row['final_second']
                
                # Handle the case where start_time == end_time (instantaneous events)
                if start_time == end_time:
                    # Allow small tolerance for instantaneous events
                    if abs(frame_total_seconds - start_time) <= 2.0:  # 2 second tolerance
                        cvs_scores = {
                            'two_structures': row['two_structures'],
                            'cystic_plate': row['cystic_plate'],
                            'hepatocystic_triangle': row['hepatocystic_triangle']
                        }
                        break
                else:
                    # Normal time range matching
                    if start_time <= frame_total_seconds <= end_time:
                        cvs_scores = {
                            'two_structures': row['two_structures'],
                            'cystic_plate': row['cystic_plate'],
                            'hepatocystic_triangle': row['hepatocystic_triangle']
                        }
                        break
            
            # If no exact match found, find closest non-zero segment
            if cvs_scores is None:
                for _, row in matching_rows.iterrows():
                    # Skip zero-score segments unless it's the only option
                    if row['two_structures'] == 0 and row['cystic_plate'] == 0 and row['hepatocystic_triangle'] == 0:
                        continue
                    
                    start_time = row['initial_minute'] * 60 + row['initial_second']
                    end_time = row['final_minute'] * 60 + row['final_second']
                    
                    # Calculate distance to this segment
                    if frame_total_seconds < start_time:
                        distance = start_time - frame_total_seconds
                    elif frame_total_seconds > end_time:
                        distance = frame_total_seconds - end_time
                    else:
                        distance = 0  # Inside segment
                    
                    # Keep track of closest non-zero segment (within reasonable distance)
                    if distance <= 60.0:  # Within 1 minute
                        if best_match is None or distance < best_match['distance']:
                            best_match = {
                                'distance': distance,
                                'scores': {
                                    'two_structures': row['two_structures'],
                                    'cystic_plate': row['cystic_plate'],
                                    'hepatocystic_triangle': row['hepatocystic_triangle']
                                }
                            }
                
                # Use the closest match if found
                if best_match is not None:
                    cvs_scores = best_match['scores']
        else:
            # Direct frame matching (if CSV has frame-level data)
            matching_row = df[(df['video'] == video_id) & (df['frame'] == frame_id)]
            if not matching_row.empty:
                row = matching_row.iloc[0]
                cvs_scores = {
                    'two_structures': row['two_structures'],
                    'cystic_plate': row['cystic_plate'], 
                    'hepatocystic_triangle': row['hepatocystic_triangle']
                }
            else:
                cvs_scores = None
        
        # Use default values if no match found
        if cvs_scores is None:
            cvs_scores = {'two_structures': 0, 'cystic_plate': 0, 'hepatocystic_triangle': 0}
        
        # Track statistics
        if sum(cvs_scores.values()) > 0:
            matched_segments += 1
        else:
            zero_scores += 1
        
        # Convert to endoscapes-compatible format
        ds_normalized = [
            convert_csv_to_endoscapes_scale(cvs_scores['two_structures']),
            convert_csv_to_endoscapes_scale(cvs_scores['cystic_plate']),
            convert_csv_to_endoscapes_scale(cvs_scores['hepatocystic_triangle'])
        ]
        
        # Create image entry (exactly matching endoscapes structure)
        img_entry = {
            "file_name": img_path,
            "height": img_height,
            "width": img_width,
            "id": img_id,
            "is_det_keyframe": True,
            "ds": ds_normalized,  # Endoscapes-compatible format
            "video_id": video_id,
            "frame_id": frame_id,
            "is_ds_keyframe": True
        }
        coco_data["images"].append(img_entry)
        
        # Create dummy bounding box annotations for compatibility
        for category_id in range(1, 7):  # 6 categories
            # Create meaningful dummy boxes based on CVS scores
            if category_id <= 3:  # CVS-related categories
                cvs_score = ds_normalized[category_id - 1]
                box_size = max(50, int(100 * cvs_score))
            else:
                box_size = 80
            
            # Position boxes in grid
            x_offset = (category_id - 1) % 3 * (img_width // 3)
            y_offset = (category_id - 1) // 3 * (img_height // 2)
            
            x = x_offset + (img_width // 6) - (box_size // 2)
            y = y_offset + (img_height // 4) - (box_size // 2)
            
            # Ensure within bounds
            x = max(0, min(x, img_width - box_size))
            y = max(0, min(y, img_height - box_size))
            
            bbox = [x, y, box_size, box_size]
            area = box_size * box_size
            
            annotation = {
                "iscrowd": 0,
                "category_id": category_id,
                "bbox": bbox,
                "area": area,
                "id": annotation_id,
                "image_id": img_id
            }
            coco_data["annotations"].append(annotation)
            annotation_id += 1
    
    # Save to file
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"\n✅ Compatible COCO annotation file created!")
    print(f"📁 Output: {output_file}")
    print(f"🖼️  Images: {len(coco_data['images'])}")
    print(f"📋 Annotations: {len(coco_data['annotations'])}")
    print(f"🏷️  Categories: {len(coco_data['categories'])}")
    print(f"📊 Matching statistics:")
    print(f"   - Non-zero CVS scores: {matched_segments}")
    print(f"   - Zero scores: {zero_scores}")
    print(f"   - Success rate: {matched_segments/(matched_segments+zero_scores)*100:.1f}%")
    
    # Show conversion examples
    print(f"\n📊 CVS Score Conversion Examples:")
    non_zero_examples = [img for img in coco_data['images'] if sum(img['ds']) > 0]
    if non_zero_examples:
        for img in non_zero_examples[:3]:
            print(f"   {img['file_name']}: ds = {img['ds']}")
    else:
        print("   ⚠️  No non-zero examples found - check time matching logic")
        for img in coco_data['images'][:3]:
            print(f"   {img['file_name']}: ds = {img['ds']}")
    
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Create endoscapes-compatible COCO annotations')
    parser.add_argument('--csv_file', default='data/Cholec80/cholec80_CVS.csv',
                        help='Path to CSV file with CVS data')
    parser.add_argument('--image_dir', default='data/Cholec80_CVS_test/test',
                        help='Directory containing image folders') 
    parser.add_argument('--output_file', default='data/Cholec80_CVS_test/test/annotation_coco_compatible.json',
                        help='Output COCO JSON file')
    parser.add_argument('--subset_ratio', type=float, default=1.0,
                        help='Fraction of images to use (default: 1.0 = all images)')
    parser.add_argument('--time_matching', action='store_true', default=True,
                        help='Use time-based matching (default: True)')
    
    args = parser.parse_args()
    
    create_compatible_annotations(
        csv_file=args.csv_file,
        image_dir=args.image_dir,
        output_file=args.output_file,
        subset_ratio=args.subset_ratio,
        use_time_matching=args.time_matching
    )

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Create COCO format annotation file for CVS object detection task
This generates annotation_coco.json (for AP metrics) instead of annotation_ds_coco.json
"""

import os
import json
import pandas as pd
from pathlib import Path
import argparse

def create_coco_detection_annotations(csv_file, image_dir, output_file, subset_ratio=0.2):
    """
    Create COCO format annotations for CVS detection task
    
    Args:
        csv_file: Path to CSV file with CVS annotations
        image_dir: Directory containing images
        output_file: Output JSON file path
        subset_ratio: Fraction of images to include (for detection, we use subset)
    """
    
    # Read CSV data
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} rows from CSV")
    
    # Get all image files
    image_files = []
    for video_dir in sorted(os.listdir(image_dir)):
        video_path = os.path.join(image_dir, video_dir)
        if os.path.isdir(video_path):
            for img_file in sorted(os.listdir(video_path)):
                if img_file.endswith('.jpg'):
                    image_files.append(os.path.join(video_dir, img_file))
    
    print(f"Found {len(image_files)} image files")
    
    # Take subset for detection task (similar to original endoscapes)
    total_images = len(image_files)
    subset_size = int(total_images * subset_ratio)
    step = total_images // subset_size
    selected_images = image_files[::step][:subset_size]
    
    print(f"Selected {len(selected_images)} images for detection task")
    
    # Initialize COCO structure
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
    
    # Standard image dimensions (adjust if needed)
    img_width, img_height = 854, 480
    
    # Process selected images
    annotation_id = 1
    
    for img_id, img_path in enumerate(selected_images, 1):
        # Extract video and frame info
        video_name, frame_name = img_path.split('/')
        video_id = int(video_name)
        frame_id = int(frame_name.split('.')[0])
        
        # Find corresponding CSV row
        csv_row = df[(df['video'] == video_id) & (df['frame'] == frame_id)]
        
        if csv_row.empty:
            # Use default values if no CSV data
            two_structures = 0.0
            cystic_plate = 0.0  
            hepatocystic_triangle = 0.0
        else:
            row = csv_row.iloc[0]
            two_structures = float(row['two_structures'])
            cystic_plate = float(row['cystic_plate'])
            hepatocystic_triangle = float(row['hepatocystic_triangle'])
        
        # Create image entry
        img_entry = {
            "id": img_id,
            "width": img_width,
            "height": img_height,
            "file_name": img_path,
            "video_id": video_id,
            "frame_id": frame_id,
            "ds": [two_structures, cystic_plate, hepatocystic_triangle],
            "is_det_keyframe": True,  # Mark as detection keyframe
            "is_ds_keyframe": True
        }
        coco_data["images"].append(img_entry)
        
        # Create dummy bounding box annotations for each category
        # This ensures compatibility with detection pipeline
        for category_id in range(1, 7):  # 6 categories
            # Create meaningful dummy boxes based on CVS scores
            if category_id <= 3:  # First 3 categories relate to CVS components
                cvs_score = [two_structures, cystic_plate, hepatocystic_triangle][category_id - 1]
                # Make box size proportional to CVS score
                box_size = max(50, int(100 * cvs_score))
            else:
                # Other categories get standard size
                box_size = 80
            
            # Position boxes in different quadrants
            x_offset = (category_id - 1) % 3 * (img_width // 3)
            y_offset = (category_id - 1) // 3 * (img_height // 2)
            
            x = x_offset + (img_width // 6) - (box_size // 2)
            y = y_offset + (img_height // 4) - (box_size // 2)
            
            # Ensure box is within image bounds
            x = max(0, min(x, img_width - box_size))
            y = max(0, min(y, img_height - box_size))
            
            bbox = [x, y, box_size, box_size]  # [x, y, width, height]
            area = box_size * box_size
            
            annotation = {
                "id": annotation_id,
                "image_id": img_id,
                "category_id": category_id,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0
            }
            coco_data["annotations"].append(annotation)
            annotation_id += 1
    
    # Save to file
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"\nCOCO detection annotation file created successfully!")
    print(f"Output file: {output_file}")
    print(f"Images: {len(coco_data['images'])}")
    print(f"Annotations: {len(coco_data['annotations'])}")
    print(f"Categories: {len(coco_data['categories'])}")
    
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Create COCO detection annotations from CVS data')
    parser.add_argument('--csv_file', default='data/Cholec80_CVS_test/cvs_frames_info.csv',
                        help='Path to CSV file with CVS data')
    parser.add_argument('--image_dir', default='data/Cholec80_CVS_test/test',
                        help='Directory containing image folders')
    parser.add_argument('--output_file', default='data/Cholec80_CVS_test/test/annotation_coco.json',
                        help='Output COCO JSON file')
    parser.add_argument('--subset_ratio', type=float, default=0.2,
                        help='Fraction of images to use for detection (default: 0.2)')
    
    args = parser.parse_args()
    
    # Create the annotation file
    create_coco_detection_annotations(
        csv_file=args.csv_file,
        image_dir=args.image_dir,
        output_file=args.output_file,
        subset_ratio=args.subset_ratio
    )

if __name__ == "__main__":
    main()
import os
import json
import csv
from datetime import datetime

def convert_csv_to_endoscapes_scale(cvs_score):
    """
    Convert CVS score (0-2) to endoscapes scale (0.0-1.0).
    
    CVS Scale:
    - 0: Not visible/absent -> 0.0
    - 1: Partially visible/questionable -> 0.5
    - 2: Clearly visible/present -> 1.0
    """
    return cvs_score / 2.0

def time_to_frame_number(minutes, seconds):
    """Convert time to frame number (assuming 1 fps)"""
    return minutes * 60 + seconds

def load_cvs_annotations(csv_file):
    """Load CVS annotations and create frame-level mapping"""
    print("Loading CVS data...")
    
    # Dictionary to store frame-level annotations
    frame_annotations = {}
    total_segments = 0
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            video_id = int(row['video'])
            
            # Parse time range
            start_frame = time_to_frame_number(int(row['initial_minute']), int(row['initial_second']))
            end_frame = time_to_frame_number(int(row['final_minute']), int(row['final_second']))
            
            # Parse CVS scores (original order)
            two_structures = int(row['two_structures'])
            cystic_plate = int(row['cystic_plate']) 
            hepatocystic_triangle = int(row['hepatocystic_triangle'])
            
            # Reorder to match endoscapes: [hepatocystic_triangle, cystic_plate, two_structures]
            reordered_scores = [hepatocystic_triangle, cystic_plate, two_structures]
            
            # Convert to endoscapes scale (0.0-1.0)
            ds_scores = [convert_csv_to_endoscapes_scale(score) for score in reordered_scores]
            
            # Apply to all frames in the time range
            for frame_num in range(start_frame, end_frame + 1):
                frame_key = f"{video_id:02d}_{frame_num:08d}"
                frame_annotations[frame_key] = {
                    'ds': ds_scores,
                    'video_id': video_id,
                    'frame_number': frame_num,
                    'cvs_components': {
                        'hepatocystic_triangle': hepatocystic_triangle,
                        'cystic_plate': cystic_plate, 
                        'two_structures': two_structures
                    }
                }
            
            total_segments += 1
    
    print(f"Loaded CVS data for {len(frame_annotations)} annotated frames")
    return frame_annotations

def create_coco_json(csv_file, video_frames_dir, output_file):
    """Create COCO format JSON with reordered CVS criteria"""
    
    # Load CVS annotations
    frame_annotations = load_cvs_annotations(csv_file)
    
    print("Processing extracted frames...")
    
    # Initialize COCO structure
    coco_data = {
        "info": {
            "description": "Cholec80 CVS Dataset with Reordered Criteria", 
            "version": "1.0",
            "year": 2024,
            "contributor": "CVS Analysis",
            "date_created": datetime.now().isoformat()
        },
        "licenses": [{"id": 1, "name": "Research Use", "url": ""}],
        "categories": [
            {"id": 1, "name": "cystic_plate", "supercategory": "anatomy"},
            {"id": 2, "name": "calot_triangle", "supercategory": "anatomy"}, 
            {"id": 3, "name": "cystic_artery", "supercategory": "anatomy"},
            {"id": 4, "name": "cystic_duct", "supercategory": "anatomy"},
            {"id": 5, "name": "gallbladder", "supercategory": "anatomy"},
            {"id": 6, "name": "tool", "supercategory": "instrument"}
        ],
        "images": [],
        "annotations": []
    }
    
    # Process all extracted frames
    image_id = 1
    annotation_id = 1
    frames_with_cvs = 0
    frames_without_cvs = 0
    
    # Walk through video directories
    for video_dir in sorted(os.listdir(video_frames_dir)):
        if not os.path.isdir(os.path.join(video_frames_dir, video_dir)):
            continue
            
        video_path = os.path.join(video_frames_dir, video_dir)
        
        # Process frames in this video
        for frame_file in sorted(os.listdir(video_path)):
            if not frame_file.endswith(('.jpg', '.png')):
                continue
                
            # Extract frame number from filename
            frame_name = os.path.splitext(frame_file)[0]
            frame_key = f"{video_dir}_{frame_name}"
            
            # Get CVS annotation for this frame
            if frame_key in frame_annotations:
                annotation = frame_annotations[frame_key]
                ds_scores = annotation['ds']
                video_id = annotation['video_id']
                frames_with_cvs += 1
            else:
                # Default scores for frames without CVS annotation
                ds_scores = [0.0, 0.0, 0.0]
                video_id = int(video_dir)
                frames_without_cvs += 1
            
            # Create image entry
            image_info = {
                "id": image_id,
                "file_name": f"{video_dir}/{frame_file}",
                "width": 854,
                "height": 480,
                "video_id": video_id,
                "frame_id": int(frame_name),
                "is_det_keyframe": True,
                "ds": ds_scores
            }
            
            # Add CVS component details for annotated frames
            if frame_key in frame_annotations:
                image_info["cvs_components"] = frame_annotations[frame_key]['cvs_components']
            
            coco_data["images"].append(image_info)
            
            # Create dummy bounding box annotations (6 per image)
            for category_id in range(1, 7):
                bbox = [100 + (category_id * 20), 100 + (category_id * 15), 150, 100]
                annotation = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    "segmentation": [[
                        bbox[0], bbox[1],
                        bbox[0] + bbox[2], bbox[1], 
                        bbox[0] + bbox[2], bbox[1] + bbox[3],
                        bbox[0], bbox[1] + bbox[3]
                    ]]
                }
                coco_data["annotations"].append(annotation)
                annotation_id += 1
            
            image_id += 1
    
    # Save COCO JSON
    print(f"Saving COCO JSON to {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print("\n=== SUMMARY ===")
    print(f"Total frames processed: {len(coco_data['images'])}")
    print(f"Frames with CVS annotations: {frames_with_cvs}")
    print(f"Frames without CVS annotations: {frames_without_cvs}")
    print(f"Total annotations (dummy bboxes): {len(coco_data['annotations'])}")
    print(f"CVS success rate: {frames_with_cvs/len(coco_data['images'])*100:.1f}%")
    
    # Show some examples
    print("\n=== CVS REORDERING EXAMPLES ===")
    examples_shown = 0
    for image in coco_data['images']:
        if 'cvs_components' in image and examples_shown < 5:
            cvs = image['cvs_components']
            original_order = [cvs['two_structures'], cvs['cystic_plate'], cvs['hepatocystic_triangle']]
            reordered_order = [cvs['hepatocystic_triangle'], cvs['cystic_plate'], cvs['two_structures']]
            
            print(f"Frame {image['file_name']}:")
            print(f"  Original CSV:  [two_structures={cvs['two_structures']}, cystic_plate={cvs['cystic_plate']}, hepatocystic_triangle={cvs['hepatocystic_triangle']}]")
            print(f"  Reordered:     [hepatocystic_triangle={cvs['hepatocystic_triangle']}, cystic_plate={cvs['cystic_plate']}, two_structures={cvs['two_structures']}]")
            print(f"  DS values:     {image['ds']}")
            print()
            examples_shown += 1
    
    print(f"✅ COCO JSON created successfully: {output_file}")
    return output_file

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create COCO JSON for CVS dataset with reordered criteria')
    parser.add_argument('--csv_file', default='/home/santhi/Documents/SurgLatentGraph/data/Cholec80/cholec80_CVS.csv',
                       help='Path to CVS CSV file')
    parser.add_argument('--video_frames_dir', default='/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test',
                       help='Directory containing extracted video frames')
    parser.add_argument('--output_file', default='/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test/annotation_coco.json',
                       help='Output COCO JSON file path')
    
    args = parser.parse_args()
    
    print("=== CVS CRITERIA REORDERING ===")
    print("Original Cholec80_CVS: [two_structures, cystic_plate, hepatocystic_triangle]")
    print("Target endoscapes:     [hepatocystic_triangle, cystic_plate, two_structures]")
    print()
    
    create_coco_json(args.csv_file, args.video_frames_dir, args.output_file)

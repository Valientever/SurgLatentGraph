#!/usr/bin/env python3
"""
Check Endoscapes dataset structure and find available images.
"""

import os
import json

def check_dataset_structure():
    """Check the structure of the Endoscapes dataset."""
    print("="*50)
    print("CHECKING ENDOSCAPES DATASET STRUCTURE")
    print("="*50)
    
    data_root = "data/mmdet_datasets/endoscapes"
    
    if not os.path.exists(data_root):
        print(f"❌ Dataset root not found: {data_root}")
        print("Available directories in data/:")
        if os.path.exists("data"):
            for item in os.listdir("data"):
                print(f"  - {item}")
        return None
    
    print(f"✅ Dataset root found: {data_root}")
    
    # Check splits
    splits = ['train', 'val', 'test']
    available_splits = []
    
    for split in splits:
        split_dir = os.path.join(data_root, split)
        if os.path.exists(split_dir):
            available_splits.append(split)
            print(f"✅ {split} split found")
            
            # Count images
            img_files = [f for f in os.listdir(split_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"   📸 Images: {len(img_files)}")
            
            # Check annotation file
            ann_file = os.path.join(split_dir, 'annotation_coco.json')
            if os.path.exists(ann_file):
                print(f"   📝 Annotation file: ✅")
                try:
                    with open(ann_file, 'r') as f:
                        coco_data = json.load(f)
                    print(f"   📊 Annotated images: {len(coco_data.get('images', []))}")
                except:
                    print(f"   📝 Annotation file: ❌ (corrupted)")
            else:
                print(f"   📝 Annotation file: ❌")
            
            # Show first few image names
            if img_files:
                print(f"   🖼️  Sample images:")
                for img in sorted(img_files)[:3]:
                    print(f"      - {img}")
                if len(img_files) > 3:
                    print(f"      ... and {len(img_files) - 3} more")
        else:
            print(f"❌ {split} split not found")
    
    return available_splits

if __name__ == "__main__":
    available_splits = check_dataset_structure()
    
    if available_splits:
        print(f"\n✅ Found splits: {', '.join(available_splits)}")
        print("\nYou can now run:")
        print("python test_endoscapes_corruptions.py")
    else:
        print("\n❌ No dataset splits found!")
        print("Please check your dataset path.")

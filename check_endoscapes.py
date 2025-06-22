#!/usr/bin/env python3
"""
Simple script to check Endoscapes dataset structure and find images.
"""

import os

def check_endoscapes_dataset():
    """Check the structure and contents of the Endoscapes dataset."""
    print("="*50)
    print("CHECKING ENDOSCAPES DATASET")
    print("="*50)
    
    # Expected dataset path
    data_root = "data/mmdet_datasets/endoscapes"
    
    if not os.path.exists(data_root):
        print(f"❌ Dataset root not found: {data_root}")
        
        # Check if data directory exists
        if os.path.exists("data"):
            print("\n📁 Available directories in data/:")
            for item in os.listdir("data"):
                item_path = os.path.join("data", item)
                if os.path.isdir(item_path):
                    print(f"   📂 {item}/")
                else:
                    print(f"   📄 {item}")
        else:
            print("❌ No 'data' directory found")
        
        return False
    
    print(f"✅ Dataset root found: {data_root}")
    
    # Check each split
    splits = ['train', 'val', 'test']
    total_images = 0
    available_splits = []
    
    for split in splits:
        split_dir = os.path.join(data_root, split)
        
        if os.path.exists(split_dir):
            available_splits.append(split)
            
            # Count image files
            img_files = []
            for file in os.listdir(split_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    img_files.append(file)
            
            print(f"✅ {split} split: {len(img_files)} images")
            total_images += len(img_files)
            
            # Show first few image names
            if img_files:
                print(f"   📸 Sample files:")
                for img in sorted(img_files)[:3]:
                    print(f"      - {img}")
                if len(img_files) > 3:
                    print(f"      ... and {len(img_files) - 3} more")
            
            # Check for annotation file
            ann_file = os.path.join(split_dir, 'annotation_coco.json')
            if os.path.exists(ann_file):
                print(f"   📝 Annotation file: ✅")
            else:
                print(f"   📝 Annotation file: ❌")
        else:
            print(f"❌ {split} split not found")
    
    print(f"\n📊 Summary:")
    print(f"   Available splits: {available_splits}")
    print(f"   Total images: {total_images}")
    
    if total_images > 0:
        print(f"\n✅ Dataset ready for corruption testing!")
        return True
    else:
        print(f"\n❌ No images found in dataset!")
        return False

if __name__ == "__main__":
    if check_endoscapes_dataset():
        print("\n🚀 You can now run:")
        print("   python test_real_corruptions.py")
    else:
        print("\n💡 Please check your dataset path and structure.")

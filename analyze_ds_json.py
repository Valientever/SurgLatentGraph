#!/usr/bin/env python3
"""
Analyze DS COCO JSON file structure and statistics
"""

import json
import sys
from collections import Counter

def analyze_ds_coco_json(json_file):
    """Analyze the DS COCO JSON file structure"""
    
    print(f"📊 Analyzing: {json_file}")
    print("=" * 60)
    
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Basic structure
        print("📋 JSON Structure:")
        for key in data.keys():
            if isinstance(data[key], list):
                print(f"  {key}: {len(data[key])} items")
            elif isinstance(data[key], dict):
                print(f"  {key}: {len(data[key])} keys")
            else:
                print(f"  {key}: {type(data[key])}")
        
        # Images analysis
        if 'images' in data:
            images = data['images']
            print(f"\n🖼️  Images Analysis ({len(images)} total):")
            
            # Video ID distribution
            video_ids = [img.get('video_id', 0) for img in images]
            video_counts = Counter(video_ids)
            print(f"  Video range: {min(video_ids)} - {max(video_ids)}")
            print(f"  Videos represented: {len(video_counts)}")
            
            # DS scores analysis
            ds_scores = []
            for img in images:
                if 'ds' in img:
                    ds_scores.append(tuple(img['ds']))
            
            if ds_scores:
                unique_ds = set(ds_scores)
                print(f"  Unique DS patterns: {len(unique_ds)}")
                
                # Show most common DS patterns
                ds_counts = Counter(ds_scores)
                print(f"  Most common DS patterns:")
                for pattern, count in ds_counts.most_common(5):
                    print(f"    {pattern}: {count} frames ({count/len(images)*100:.1f}%)")
                
                # Non-zero DS patterns
                non_zero = [ds for ds in ds_scores if sum(ds) > 0]
                print(f"  Frames with non-zero DS: {len(non_zero)} ({len(non_zero)/len(images)*100:.1f}%)")
            
            # Show sample images
            print(f"\n📄 Sample Image Entries (first 3):")
            for i, img in enumerate(images[:3]):
                print(f"  Image {i+1}:")
                print(f"    file_name: {img.get('file_name', 'N/A')}")
                print(f"    video_id: {img.get('video_id', 'N/A')}")
                print(f"    frame_id: {img.get('frame_id', 'N/A')}")
                print(f"    ds: {img.get('ds', 'N/A')}")
                if 'cvs_components' in img:
                    print(f"    cvs_components: {img['cvs_components']}")
                print()
        
        # Annotations analysis
        if 'annotations' in data:
            annotations = data['annotations']
            print(f"📝 Annotations: {len(annotations)} total")
            
            # Category distribution
            if annotations:
                categories = [ann.get('category_id', 0) for ann in annotations]
                cat_counts = Counter(categories)
                print(f"  Category distribution:")
                for cat_id, count in sorted(cat_counts.items()):
                    print(f"    Category {cat_id}: {count} annotations")
        
        # Categories analysis
        if 'categories' in data:
            categories = data['categories']
            print(f"\n🏷️  Categories ({len(categories)} total):")
            for cat in categories:
                print(f"  {cat.get('id', '?')}: {cat.get('name', 'Unknown')}")
        
        # DS weights if present
        if 'ds_weights' in data:
            weights = data['ds_weights']
            print(f"\n⚖️  DS Weights: {weights}")
        
        print("\n✅ Analysis complete!")
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON parsing error: {e}")
    except FileNotFoundError:
        print(f"❌ File not found: {json_file}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    json_file = "/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test/annotation_ds_coco.json"
    analyze_ds_coco_json(json_file)
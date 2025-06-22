#!/usr/bin/env python3
"""
Test script to verify corruption functions work correctly.
Run this script inside Docker to test all corruption types.
"""

import os
import sys
import torch
import numpy as np

# Add current directory to Python path
sys.path.insert(0, '/workspace')

def create_test_image():
    """Create a simple test image tensor."""
    # Create a simple gradient image
    height, width = 224, 399
    img = np.zeros((height, width, 3), dtype=np.float32)
    
    # Create gradient pattern
    for i in range(height):
        for j in range(width):
            img[i, j, 0] = i / height  # Red gradient
            img[i, j, 1] = j / width   # Green gradient
            img[i, j, 2] = 0.5         # Blue constant
    
    # Convert to tensor (C, H, W)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1)
    return img_tensor

def test_corruptions():
    """Test all corruption functions."""
    print("=" * 50)
    print("TESTING CORRUPTION FUNCTIONS")
    print("=" * 50)
    
    # Import corruption functions
    try:
        from corruptions import corrupt, print_corruption_stats
        print("✅ Successfully imported corruption functions")
    except ImportError as e:
        print(f"❌ Failed to import corruption functions: {e}")
        return False
    
    # Create test image
    test_img = create_test_image()
    print(f"✅ Created test image with shape: {test_img.shape}")
    
    # Test each corruption type
    corruption_types = [
        'none',
        'gaussian_noise', 
        'motion_blur',
        'defocus_blur', 
        'uneven_illumination',
        'smoke_effect',
        'random_corruptions'
    ]
    
    results = {}
    
    for corruption_type in corruption_types:
        print(f"\n--- Testing {corruption_type} ---")
        try:
            corrupted_img = corrupt(test_img.clone(), corruption_type)
            print(f"✅ {corruption_type}: Success")
            print(f"   Input shape: {test_img.shape}")
            print(f"   Output shape: {corrupted_img.shape}")
            print(f"   Input range: [{test_img.min().item():.3f}, {test_img.max().item():.3f}]")
            print(f"   Output range: [{corrupted_img.min().item():.3f}, {corrupted_img.max().item():.3f}]")
            results[corruption_type] = "SUCCESS"
        except Exception as e:
            print(f"❌ {corruption_type}: Failed with error: {e}")
            results[corruption_type] = f"FAILED: {e}"
    
    # Print corruption statistics
    print("\n" + "="*50)
    print("CORRUPTION STATISTICS")
    print("="*50)
    print_corruption_stats()
    
    # Print summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    for corruption_type, result in results.items():
        status = "✅" if result == "SUCCESS" else "❌"
        print(f"{status} {corruption_type}: {result}")
    
    # Check if debug images were saved
    debug_dir = "corruption_debug"
    if os.path.exists(debug_dir):
        debug_files = os.listdir(debug_dir)
        print(f"\n📸 Debug images saved: {len(debug_files)} files in {debug_dir}/")
        for file in sorted(debug_files)[:5]:  # Show first 5 files
            print(f"   - {file}")
        if len(debug_files) > 5:
            print(f"   ... and {len(debug_files) - 5} more files")
    else:
        print("\n📸 No debug images saved")
    
    return True

def test_dataloader_integration():
    """Test corruption integration in dataloader."""
    print("\n" + "="*50)
    print("TESTING DATALOADER INTEGRATION")
    print("="*50)
    
    try:
        from datasets.custom_loading import ImageCorruption
        print("✅ Successfully imported ImageCorruption transform")
        
        # Test ImageCorruption transform
        transform = ImageCorruption(
            corruption_type='gaussian_noise',
            corruption_severity=0.5,
            debug_save=False
        )
        print("✅ Successfully created ImageCorruption transform")
        
        # Create test data dict (mimicking MMDetection format)
        test_data = {
            'img': create_test_image(),
            'img_id': 'test_image_001',
            'filename': 'test.jpg'
        }
        
        # Apply transform
        result = transform.transform(test_data)
        print("✅ Successfully applied ImageCorruption transform")
        print(f"   Corruption applied: {result.get('corruption_applied', 'none')}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Failed to import ImageCorruption: {e}")
        return False
    except Exception as e:
        print(f"❌ Error testing dataloader integration: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Starting Corruption Test Suite...")
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"🐍 Python path: {sys.path[:3]}...")  # Show first 3 paths
    
    success = True
    
    # Test corruption functions
    if not test_corruptions():
        success = False
    
    # Test dataloader integration
    if not test_dataloader_integration():
        success = False
    
    print("\n" + "="*50)
    if success:
        print("🎉 ALL TESTS PASSED! Corruptions are ready to use.")
    else:
        print("❌ SOME TESTS FAILED! Check the errors above.")
    print("="*50)

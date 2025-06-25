#!/usr/bin/env python3
"""
Test script to verify corruption debug statements work.
"""

import torch
import sys
import os

# Add project root to path
sys.path.append('/home/santhi/Documents/SurgLatentGraph')

from corruptions import corrupt_with_info, add_gaussian_noise, add_smoke_effect, random_corrupt

def test_corruption_debug():
    """Test that corruption debug statements are working."""
    print("="*60)
    print("TESTING CORRUPTION DEBUG STATEMENTS")
    print("="*60)
    
    # Create a simple test image
    test_image = torch.rand(3, 224, 224)  # RGB image
    
    print(f"\nCreated test image with shape: {test_image.shape}")
    
    # Test all corruption types
    corruption_types = [
        'gaussian_noise',
        'motion_blur', 
        'defocus_blur',
        'uneven_illumination',
        'smoke_effect',
        'random_corruptions',
        'none'
    ]
    
    for corruption_type in corruption_types:
        print(f"\n{'='*40}")
        print(f"Testing corruption: {corruption_type}")
        print(f"{'='*40}")
        
        try:
            corrupted_image, actual_type = corrupt_with_info(test_image.clone(), corruption_type)
            print(f"✅ Success: {corruption_type} -> {actual_type}")
            print(f"   Input shape: {test_image.shape}")
            print(f"   Output shape: {corrupted_image.shape}")
            
            # Check if corruption actually changed the image
            diff = torch.abs(corrupted_image - test_image).mean().item()
            print(f"   Mean difference: {diff:.6f}")
            
        except Exception as e:
            print(f"❌ Error with {corruption_type}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("CORRUPTION DEBUG TEST COMPLETED")
    print(f"{'='*60}")

if __name__ == "__main__":
    test_corruption_debug()

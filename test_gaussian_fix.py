#!/usr/bin/env python3
"""
Test script to verify the fixed Gaussian noise function.
"""
import torch
import sys
import os

# Add current directory to path
sys.path.insert(0, '/home/santhi/Documents/SurgLatentGraph')

from corruptions import add_gaussian_noise

def test_gaussian_noise():
    print("Testing fixed Gaussian noise function...")
    
    # Test with uint8 image
    print("\n1. Testing with uint8 image:")
    img_uint8 = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    print(f"Original image stats - mean: {img_uint8.float().mean():.2f}, std: {img_uint8.float().std():.2f}")
    
    # Test with different noise levels
    for std in [0.1, 0.3, 0.5]:
        noisy = add_gaussian_noise(img_uint8, std=std)
        print(f"Noise std={std} - Result stats: mean: {noisy.float().mean():.2f}, std: {noisy.float().std():.2f}")
        print(f"  Shape: {noisy.shape}, dtype: {noisy.dtype}")
        print(f"  Min: {noisy.min()}, Max: {noisy.max()}")
    
    # Test with float image
    print("\n2. Testing with float image:")
    img_float = torch.rand(3, 64, 64)
    print(f"Original image stats - mean: {img_float.mean():.2f}, std: {img_float.std():.2f}")
    
    for std in [0.1, 0.3, 0.5]:
        noisy = add_gaussian_noise(img_float, std=std)
        print(f"Noise std={std} - Result stats: mean: {noisy.mean():.2f}, std: {noisy.std():.2f}")
        print(f"  Shape: {noisy.shape}, dtype: {noisy.dtype}")
        print(f"  Min: {noisy.min():.3f}, Max: {noisy.max():.3f}")
    
    print("\n✅ Gaussian noise function test completed!")
    return True

if __name__ == "__main__":
    test_gaussian_noise()

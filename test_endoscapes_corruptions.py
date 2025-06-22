#!/usr/bin/env python3
"""
Comprehensive test script for Endoscapes corruption functions.
This script loads real Endoscapes images and applies all corruption types,
generating comparison images with clean and corrupted versions side by side.
"""

import os
import sys
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import random

# Add current directory to Python path for imports
sys.path.insert(0, os.getcwd())

# Import corruption functions
from corruptions import (
    add_gaussian_noise,
    apply_motion_blur, 
    apply_defocus_blur,
    uneven_illumination,
    add_smoke_effect,
    random_corrupt,
    corrupt_with_info,
    print_corruption_stats
)

def find_endoscapes_images(max_images=5):
    """
    Find Endoscapes dataset images.
    
    Args:
        max_images (int): Maximum number of images to load
        
    Returns:
        list: List of (image_path, image_tensor) tuples
    """
    images = []
    
    # Possible dataset locations in Docker
    possible_paths = [
        "data/mmdet_datasets/endoscapes",
        "data/Endoscapes", 
        "data/endoscapes",
        "/workspace/data/endoscapes",
        "/workspace/data/mmdet_datasets/endoscapes"
    ]
    
    print("🔍 Searching for Endoscapes dataset...")
    
    for base_path in possible_paths:
        if not os.path.exists(base_path):
            continue
            
        print(f"✅ Found dataset directory: {base_path}")
        
        # Check different splits
        for split in ['train', 'val', 'test']:
            split_path = os.path.join(base_path, split)
            
            if not os.path.exists(split_path):
                continue
                
            print(f"  📁 Checking {split} split...")
            
            # Get image files
            image_files = [f for f in os.listdir(split_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if not image_files:
                continue
                
            print(f"  🖼️  Found {len(image_files)} images in {split}")
            
            # Load first few images
            for img_file in sorted(image_files)[:max_images]:
                img_path = os.path.join(split_path, img_file)
                
                try:
                    # Load and convert image
                    img = Image.open(img_path).convert('RGB')
                    
                    # Resize to standard size for consistency
                    img = img.resize((256, 256))
                    
                    # Convert to tensor (C, H, W) in range [0, 1]
                    img_array = np.array(img) / 255.0
                    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
                    
                    images.append((img_path, img_tensor))
                    print(f"  ✅ Loaded: {img_file}")
                    
                    if len(images) >= max_images:
                        return images
                        
                except Exception as e:
                    print(f"  ❌ Failed to load {img_file}: {e}")
                    continue
    
    # If no real images found, create synthetic test images
    if not images:
        print("⚠️  No Endoscapes images found, creating synthetic test images...")
        for i in range(3):
            # Create colorful synthetic image
            img_array = np.random.rand(256, 256, 3).astype(np.float32)
            
            # Add some structure (gradients, shapes)
            x, y = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256))
            img_array[:, :, 0] = x * 0.5 + img_array[:, :, 0] * 0.5
            img_array[:, :, 1] = y * 0.5 + img_array[:, :, 1] * 0.5
            img_array[:, :, 2] = (x + y) * 0.25 + img_array[:, :, 2] * 0.75
            
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
            images.append((f"synthetic_image_{i+1}.png", img_tensor))
    
    print(f"📊 Total images loaded: {len(images)}")
    return images

def create_corruption_comparison(image_tensor, image_name, output_dir):
    """
    Create a comprehensive comparison image showing original and all corruptions.
    
    Args:
        image_tensor (torch.Tensor): Original image tensor
        image_name (str): Name for the image file
        output_dir (str): Output directory
    """
    # Define all corruption types to test
    corruption_types = [
        ('none', 'Original'),
        ('gaussian_noise', 'Gaussian Noise'),
        ('motion_blur', 'Motion Blur'),
        ('defocus_blur', 'Defocus Blur'),
        ('uneven_illumination', 'Uneven Illumination'),
        ('smoke_effect', 'Smoke Effect'),
        ('random_corruptions', 'Random Corruption')
    ]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f'Corruption Comparison: {image_name}', fontsize=16, fontweight='bold')
    
    corruption_results = {}
    
    for idx, (corruption_type, corruption_label) in enumerate(corruption_types):
        row = idx // 4
        col = idx % 4
        ax = axes[row, col]
        
        try:
            if corruption_type == 'none':
                corrupted_img = image_tensor.clone()
                actual_corruption = 'none'
            else:
                # Apply corruption and get info about what was actually applied
                corrupted_img, actual_corruption = corrupt_with_info(image_tensor.clone(), corruption_type)
            
            # Convert tensor to displayable format
            if corrupted_img.dim() == 3:  # (C, H, W)
                img_display = corrupted_img.permute(1, 2, 0).cpu().numpy()
            else:  # Handle other dimensions
                img_display = corrupted_img.squeeze().permute(1, 2, 0).cpu().numpy()
            
            # Clip values to [0, 1] for display
            img_display = np.clip(img_display, 0, 1)
            
            # Display image
            ax.imshow(img_display)
            ax.set_title(f'{corruption_label}\n({actual_corruption})', fontsize=10, fontweight='bold')
            ax.axis('off')
            
            # Calculate and display difference statistics
            if corruption_type != 'none':
                diff = torch.abs(corrupted_img - image_tensor).mean().item()
                ax.text(0.02, 0.98, f'Diff: {diff:.4f}', transform=ax.transAxes, 
                       fontsize=8, verticalalignment='top', 
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            corruption_results[corruption_type] = {
                'success': True,
                'actual_corruption': actual_corruption,
                'image': corrupted_img
            }
            
            print(f"✅ {corruption_label}: Applied successfully")
            
        except Exception as e:
            # Handle errors gracefully
            ax.text(0.5, 0.5, f'ERROR:\n{str(e)[:50]}...', transform=ax.transAxes,
                   fontsize=8, ha='center', va='center',
                   bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
            ax.set_title(f'{corruption_label}\n(FAILED)', fontsize=10, color='red')
            ax.axis('off')
            
            corruption_results[corruption_type] = {
                'success': False,
                'error': str(e),
                'actual_corruption': None
            }
            
            print(f"❌ {corruption_label}: Failed - {e}")
    
    # Remove extra subplot if needed
    if len(corruption_types) == 7:
        axes[1, 3].remove()
    
    plt.tight_layout()
    
    # Save comparison image
    base_name = os.path.splitext(os.path.basename(image_name))[0]
    output_path = os.path.join(output_dir, f'{base_name}_corruption_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Saved comparison: {output_path}")
    return corruption_results

def main():
    """Main function to test all corruptions on Endoscapes images."""
    print("="*60)
    print("🧪 ENDOSCAPES CORRUPTION TESTING")
    print("="*60)
    
    # Create output directory
    output_dir = "endoscapes_corruption_test"
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")
    
    # Find and load images
    images = find_endoscapes_images(max_images=3)
    
    if not images:
        print("❌ No images found to test!")
        return
    
    # Test corruptions on each image
    all_results = {}
    
    for img_path, img_tensor in images:
        img_name = os.path.basename(img_path)
        print(f"\n🖼️  Testing corruptions on: {img_name}")
        print(f"   Image shape: {img_tensor.shape}")
        print(f"   Image range: [{img_tensor.min():.3f}, {img_tensor.max():.3f}]")
        
        # Create corruption comparison
        results = create_corruption_comparison(img_tensor, img_name, output_dir)
        all_results[img_name] = results
    
    # Print summary
    print("\n" + "="*60)
    print("📊 CORRUPTION TEST SUMMARY")
    print("="*60)
    
    corruption_types = ['gaussian_noise', 'motion_blur', 'defocus_blur', 
                       'uneven_illumination', 'smoke_effect', 'random_corruptions']
    
    for corruption_type in corruption_types:
        success_count = sum(1 for results in all_results.values() 
                          if results.get(corruption_type, {}).get('success', False))
        total_count = len(all_results)
        
        if success_count == total_count:
            print(f"✅ {corruption_type}: {success_count}/{total_count} successful")
        else:
            print(f"❌ {corruption_type}: {success_count}/{total_count} successful")
    
    # Print corruption statistics if available
    print_corruption_stats()
    
    print(f"\n🎉 Testing complete! Check '{output_dir}' for results.")

if __name__ == "__main__":
    main()

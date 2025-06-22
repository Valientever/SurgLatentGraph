#!/usr/bin/env python3
"""
Test corruptions on real Endoscapes dataset images.
This script loads actual surgical images and applies all corruption types to verify they work.
"""

import os
import sys
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import json

# Add current directory to Python path
sys.path.insert(0, '/workspace')

def load_endoscapes_image(data_root="data/mmdet_datasets/endoscapes", max_images=3):
    """
    Load real images from the Endoscapes dataset.
    
    Returns:
        list: List of (image_tensor, image_info) tuples
    """
    images = []
    
    print(f"Looking for images in: {data_root}")
    
    # Try different splits
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(data_root, split)
        
        if not os.path.exists(img_dir):
            print(f"❌ Directory {img_dir} not found")
            continue
            
        print(f"✅ Found directory: {img_dir}")
        
        # List image files
        img_files = [f for f in os.listdir(img_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not img_files:
            print(f"❌ No image files found in {img_dir}")
            continue
            
        print(f"✅ Found {len(img_files)} images in {split}")
        
        # Load first few images
        for img_file in sorted(img_files)[:max_images]:
            img_path = os.path.join(img_dir, img_file)
            
            try:
                # Load image using OpenCV
                img = cv2.imread(img_path)
                if img is None:
                    print(f"❌ Failed to load {img_file}")
                    continue
                
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Convert to tensor (C, H, W) and normalize to [0, 1]
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                
                # Store image info
                img_info = {
                    'filename': img_file,
                    'split': split,
                    'path': img_path,
                    'shape': img_tensor.shape,
                    'original_shape': img.shape
                }
                
                images.append((img_tensor, img_info))
                print(f"✅ Loaded {img_file} - Shape: {img_tensor.shape}")
                
                if len(images) >= max_images:
                    return images
                    
            except Exception as e:
                print(f"❌ Error loading {img_file}: {e}")
                continue
    
    return images

def save_corruption_comparison(original_img, corrupted_img, corruption_name, save_path, img_info):
    """
    Save side-by-side comparison of original and corrupted image.
    """
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
        
        # Convert tensors to numpy for display
        def tensor_to_numpy(tensor):
            if tensor.dim() == 3:  # (C, H, W)
                return tensor.permute(1, 2, 0).cpu().numpy()
            return tensor.cpu().numpy()
        
        original_np = np.clip(tensor_to_numpy(original_img), 0, 1)
        corrupted_np = np.clip(tensor_to_numpy(corrupted_img), 0, 1)
        
        # Display original
        ax1.imshow(original_np)
        ax1.set_title(f"Original\n{img_info['filename']}\nShape: {img_info['shape']}")
        ax1.axis('off')
        
        # Display corrupted
        ax2.imshow(corrupted_np)
        ax2.set_title(f"{corruption_name.replace('_', ' ').title()}\nRange: [{corrupted_img.min():.3f}, {corrupted_img.max():.3f}]")
        ax2.axis('off')
        
        plt.tight_layout()
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📸 Saved: {save_path}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to save {save_path}: {e}")
        plt.close()
        return False

def save_all_corruptions_grid(original_img, corrupted_images, save_path, img_info):
    """
    Save a grid showing original and all corrupted versions.
    """
    try:
        num_images = len(corrupted_images) + 1  # +1 for original
        cols = 3
        rows = (num_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Helper function to convert tensor to displayable numpy array
        def tensor_to_numpy(tensor):
            if tensor.dim() == 3:  # (C, H, W)
                return np.clip(tensor.permute(1, 2, 0).cpu().numpy(), 0, 1)
            return np.clip(tensor.cpu().numpy(), 0, 1)
        
        # Plot original image
        axes[0, 0].imshow(tensor_to_numpy(original_img))
        axes[0, 0].set_title(f"Original\n{img_info['filename']}")
        axes[0, 0].axis('off')
        
        # Plot corrupted images
        plot_idx = 1
        for corruption_name, corrupted_img in corrupted_images.items():
            row = plot_idx // cols
            col = plot_idx % cols
            
            if row < rows:
                axes[row, col].imshow(tensor_to_numpy(corrupted_img))
                axes[row, col].set_title(corruption_name.replace('_', ' ').title())
                axes[row, col].axis('off')
            
            plot_idx += 1
        
        # Hide unused subplots
        for i in range(plot_idx, rows * cols):
            row = i // cols
            col = i % cols
            if row < rows:
                axes[row, col].axis('off')
        
        plt.tight_layout()
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📸 Saved grid: {save_path}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to save grid {save_path}: {e}")
        plt.close()
        return False

def test_corruptions_on_endoscapes():
    """
    Main function to test all corruptions on real Endoscapes images.
    """
    print("="*70)
    print("TESTING CORRUPTIONS ON REAL ENDOSCAPES SURGICAL IMAGES")
    print("="*70)
    
    # Import corruption functions
    try:
        from corruptions import corrupt_with_info, print_corruption_stats
        print("✅ Successfully imported corruption functions")
    except ImportError as e:
        print(f"❌ Failed to import corruption functions: {e}")
        print("Make sure corruptions.py is in the current directory")
        return False
    
    # Load real surgical images
    print("\n--- Loading Real Endoscapes Images ---")
    images = load_endoscapes_image(max_images=2)  # Load 2 images for testing
    
    if not images:
        print("❌ No images found!")
        print("Please check that your dataset is at: data/mmdet_datasets/endoscapes/")
        return False
    
    print(f"✅ Successfully loaded {len(images)} surgical images")
    
    # Create output directory
    output_dir = "corruption_debug"
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")
    
    # Define corruption types to test
    corruption_types = [
        'gaussian_noise',
        'motion_blur',
        'defocus_blur', 
        'uneven_illumination',
        'smoke_effect',
        'random_corruptions'
    ]
    
    print(f"\n--- Testing {len(corruption_types)} Corruption Types ---")
    
    # Test corruptions on each image
    for img_idx, (original_img, img_info) in enumerate(images):
        print(f"\n🏥 Processing Surgical Image {img_idx + 1}: {img_info['filename']}")
        print(f"   Original shape: {img_info['shape']}")
        print(f"   Original range: [{original_img.min():.3f}, {original_img.max():.3f}]")
        
        corrupted_images = {}
        success_count = 0
        
        # Apply each corruption type
        for corruption_type in corruption_types:
            print(f"\n  🔧 Applying {corruption_type}...")
            
            try:
                # Apply corruption
                corrupted_img, actual_corruption_name = corrupt_with_info(original_img.clone(), corruption_type)
                
                # Use the actual corruption name for display and filename
                display_corruption_name = actual_corruption_name
                
                # Verify corruption was applied
                if torch.equal(original_img, corrupted_img) and corruption_type != 'none':
                    print(f"    ⚠️  Warning: Image unchanged for {corruption_type}")
                else:
                    print(f"    ✅ Success!")
                
                corrupted_images[display_corruption_name] = corrupted_img
                success_count += 1
                
                print(f"    📊 Output shape: {corrupted_img.shape}")
                print(f"    📊 Output range: [{corrupted_img.min():.3f}, {corrupted_img.max():.3f}]")
                
                # Save individual comparison
                # Clean filename for filesystem
                clean_corruption_name = display_corruption_name.replace(' ', '_').replace('(', '').replace(')', '')
                comparison_filename = f"{img_info['filename'].split('.')[0]}_{clean_corruption_name}_comparison.png"
                comparison_path = os.path.join(output_dir, comparison_filename)
                
                save_corruption_comparison(original_img, corrupted_img, display_corruption_name, 
                                         comparison_path, img_info)
                
            except Exception as e:
                print(f"    ❌ Failed: {e}")
                continue
        
        print(f"\n  📈 Results for {img_info['filename']}: {success_count}/{len(corruption_types)} corruptions successful")
        
        # Save grid with all corruptions for this image
        if corrupted_images:
            grid_filename = f"{img_info['filename'].split('.')[0]}_all_corruptions_grid.png"
            grid_path = os.path.join(output_dir, grid_filename)
            
            save_all_corruptions_grid(original_img, corrupted_images, grid_path, img_info)
    
    # Print final statistics
    print("\n" + "="*70)
    print("CORRUPTION TESTING COMPLETE")
    print("="*70)
    
    # Show corruption statistics
    print_corruption_stats()
    
    # List generated files
    if os.path.exists(output_dir):
        debug_files = [f for f in os.listdir(output_dir) if f.endswith('.png')]
        print(f"\n📸 Generated {len(debug_files)} visualization images:")
        
        comparison_files = [f for f in debug_files if 'comparison' in f]
        grid_files = [f for f in debug_files if 'grid' in f]
        
        print(f"   🔍 Comparison images: {len(comparison_files)}")
        for f in sorted(comparison_files)[:5]:  # Show first 5
            print(f"      - {f}")
        if len(comparison_files) > 5:
            print(f"      ... and {len(comparison_files) - 5} more")
        
        print(f"   🗂️  Grid images: {len(grid_files)}")
        for f in sorted(grid_files):
            print(f"      - {f}")
    
    print(f"\n🎯 All images saved in: {output_dir}/")
    print("You can now examine these images to verify corruption effects!")
    
    return True

if __name__ == "__main__":
    print("🧪 Starting Corruption Test on Real Surgical Images...")
    
    # Test corruptions
    success = test_corruptions_on_endoscapes()
    
    if success:
        print("\n🎉 CORRUPTION TESTING SUCCESSFUL!")
        print("Check the corruption_debug/ folder for visual verification.")
        print("\nNext steps:")
        print("1. Examine the generated images to verify corruption effects")
        print("2. Run training with corruptions: ./run_train_test.sh --epochs 1 --train-corruption gaussian_noise")
    else:
        print("\n❌ CORRUPTION TESTING FAILED!")
        print("Please check the errors above and fix any issues.")

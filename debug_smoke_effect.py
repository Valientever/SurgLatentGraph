#!/usr/bin/env python3
"""
Deep debugging script for smoke effect corruption.
This script specifically tests the smoke effect with detailed analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from PIL import Image
import cv2

# Add the project root to path
sys.path.append('/home/santhi/Documents/SurgLatentGraph')

from corruptions import add_smoke_effect, generate_perlin_noise, save_debug_image

def load_test_image():
    """Load a sample image for testing."""
    # Try to load from Endoscapes dataset first
    endoscapes_paths = [
        "/home/santhi/Documents/SurgLatentGraph/data/mmdet_datasets/Endoscapes/images/train",
        "/home/santhi/Documents/SurgLatentGraph/data/Endoscapes/images/train"
    ]
    
    for path in endoscapes_paths:
        if os.path.exists(path):
            image_files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if image_files:
                image_path = os.path.join(path, image_files[0])
                print(f"Loading image: {image_path}")
                
                # Load and convert to tensor
                img = Image.open(image_path).convert('RGB')
                img = img.resize((224, 224))  # Standard size
                img_array = np.array(img) / 255.0  # Normalize to [0,1]
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
                return img_tensor
    
    # Fallback: create a synthetic test image
    print("Creating synthetic test image")
    img_array = np.random.rand(224, 224, 3).astype(np.float32)
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
    return img_tensor

def analyze_smoke_effect():
    """Analyze the smoke effect in detail."""
    print("=== SMOKE EFFECT DEEP ANALYSIS ===")
    
    # Create debug directory
    debug_dir = "smoke_debug"
    os.makedirs(debug_dir, exist_ok=True)
    
    # Load test image
    original_img = load_test_image()
    print(f"Original image shape: {original_img.shape}")
    print(f"Original image range: [{original_img.min():.3f}, {original_img.max():.3f}]")
    
    # Save original
    save_debug_image(original_img, f"{debug_dir}/original.png", "Original Image")
    
    # Test different smoke intensities
    intensities = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    for i, intensity in enumerate(intensities):
        print(f"\n--- Testing smoke intensity: {intensity} ---")
        
        # Apply smoke effect
        try:
            corrupted_img = add_smoke_effect(original_img.clone(), intensity=intensity)
            print(f"Corrupted image shape: {corrupted_img.shape}")
            print(f"Corrupted image range: [{corrupted_img.min():.3f}, {corrupted_img.max():.3f}]")
            
            # Calculate difference
            # Ensure both tensors are on the same device for comparison
            original_for_comparison = original_img.to(corrupted_img.device)
            diff = torch.abs(corrupted_img - original_for_comparison)
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()
            print(f"Max difference: {max_diff:.6f}")
            print(f"Mean difference: {mean_diff:.6f}")
            
            # Save corrupted image
            save_debug_image(corrupted_img, f"{debug_dir}/smoke_intensity_{intensity:.1f}.png", 
                           f"Smoke Effect (intensity={intensity})")
            
            # Save difference map
            save_debug_image(diff, f"{debug_dir}/diff_intensity_{intensity:.1f}.png", 
                           f"Difference Map (intensity={intensity})", denorm=False)
            
            # Check if there's actually a visible change
            if max_diff < 0.001:
                print(f"⚠️  WARNING: Very small change detected (max_diff={max_diff:.6f})")
            else:
                print(f"✅ Smoke effect applied successfully")
                
        except Exception as e:
            print(f"❌ Error applying smoke effect: {e}")
            import traceback
            traceback.print_exc()

def test_perlin_noise():
    """Test Perlin noise generation."""
    print("\n=== PERLIN NOISE ANALYSIS ===")
    
    debug_dir = "smoke_debug"
    os.makedirs(debug_dir, exist_ok=True)
    
    # Test different noise parameters
    noise_configs = [
        {"scale": 10, "intensity": 0.5},
        {"scale": 50, "intensity": 0.7},
        {"scale": 100, "intensity": 0.3}
    ]
    
    for i, config in enumerate(noise_configs):
        print(f"\n--- Testing noise: scale={config['scale']}, intensity={config['intensity']} ---")
        
        try:
            noise_pattern = generate_perlin_noise(224, 224, **config)
            print(f"Noise pattern shape: {noise_pattern.shape}")
            print(f"Noise pattern range: [{noise_pattern.min():.3f}, {noise_pattern.max():.3f}]")
            print(f"Noise pattern mean: {noise_pattern.mean():.3f}")
            print(f"Noise pattern std: {noise_pattern.std():.3f}")
            
            # Save noise pattern
            plt.figure(figsize=(8, 6))
            plt.imshow(noise_pattern, cmap='gray')
            plt.title(f"Perlin Noise (scale={config['scale']}, intensity={config['intensity']})")
            plt.colorbar()
            plt.savefig(f"{debug_dir}/noise_scale_{config['scale']}_intensity_{config['intensity']}.png")
            plt.close()
            
            # Check if noise is actually varying
            if noise_pattern.std() < 0.01:
                print(f"⚠️  WARNING: Very uniform noise (std={noise_pattern.std():.6f})")
            else:
                print(f"✅ Noise pattern looks good")
                
        except Exception as e:
            print(f"❌ Error generating noise: {e}")
            import traceback
            traceback.print_exc()

def test_smoke_steps():
    """Test each step of the smoke effect individually."""
    print("\n=== SMOKE EFFECT STEP-BY-STEP ANALYSIS ===")
    
    debug_dir = "smoke_debug"
    os.makedirs(debug_dir, exist_ok=True)
    
    # Load test image
    original_img = load_test_image()
    
    # Step 1: Convert to numpy and check
    image_np = original_img.permute(1, 2, 0).cpu().numpy()
    print(f"Step 1 - Image converted to numpy: {image_np.shape}, range: [{image_np.min():.3f}, {image_np.max():.3f}]")
    
    # Step 2: Generate noise
    h, w = image_np.shape[:2]
    intensity = 0.7
    noise_pattern = generate_perlin_noise(h, w, scale=50, intensity=intensity)
    print(f"Step 2 - Noise pattern: {noise_pattern.shape}, range: [{noise_pattern.min():.3f}, {noise_pattern.max():.3f}]")
    
    # Step 3: Make 3-channel noise
    noise_3ch = np.stack([noise_pattern] * 3, axis=-1)
    print(f"Step 3 - 3-channel noise: {noise_3ch.shape}, range: [{noise_3ch.min():.3f}, {noise_3ch.max():.3f}]")
    
    # Step 4: Apply Gaussian filter
    from scipy.ndimage import gaussian_filter
    noise_3ch_filtered = gaussian_filter(noise_3ch, sigma=5)
    print(f"Step 4 - Filtered noise: {noise_3ch_filtered.shape}, range: [{noise_3ch_filtered.min():.3f}, {noise_3ch_filtered.max():.3f}]")
    
    # Step 5: Blend with original
    print(f"Step 5 - Blending with weights: image={1.0 - intensity:.2f}, noise={intensity:.2f}")
    corrupted = cv2.addWeighted(image_np, 1.0 - intensity, noise_3ch_filtered, intensity, 0)
    print(f"Step 5 - Blended result: {corrupted.shape}, range: [{corrupted.min():.3f}, {corrupted.max():.3f}]")
    
    # Step 6: Clip and convert back
    corrupted_clipped = np.clip(corrupted, 0, 1)
    corrupted_tensor = torch.from_numpy(corrupted_clipped).permute(2, 0, 1).float()
    print(f"Step 6 - Final tensor: {corrupted_tensor.shape}, range: [{corrupted_tensor.min():.3f}, {corrupted_tensor.max():.3f}]")
    
    # Calculate final difference
    diff = torch.abs(corrupted_tensor - original_img)
    print(f"Final difference: max={diff.max():.6f}, mean={diff.mean():.6f}")
    
    # Save intermediate results
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 4, 1)
    plt.imshow(original_img.permute(1, 2, 0))
    plt.title("1. Original")
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(noise_pattern, cmap='gray')
    plt.title("2. Noise Pattern")
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(noise_3ch_filtered)
    plt.title("3. Filtered Noise (3-ch)")
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(corrupted_tensor.permute(1, 2, 0))
    plt.title("4. Final Result")
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(diff.permute(1, 2, 0))
    plt.title("5. Difference Map")
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.hist(noise_pattern.flatten(), bins=50, alpha=0.7)
    plt.title("6. Noise Histogram")
    
    plt.subplot(2, 4, 7)
    plt.hist(diff.flatten().numpy(), bins=50, alpha=0.7)
    plt.title("7. Difference Histogram")
    
    plt.subplot(2, 4, 8)
    plt.plot(noise_pattern[112, :])  # Middle row
    plt.title("8. Noise Profile (middle row)")
    
    plt.tight_layout()
    plt.savefig(f"{debug_dir}/smoke_step_by_step_analysis.png", dpi=150)
    plt.close()
    
    print(f"Step-by-step analysis saved to {debug_dir}/smoke_step_by_step_analysis.png")

def main():
    """Main debugging function."""
    print("Starting deep smoke effect debugging...")
    
    # Test 1: Perlin noise generation
    test_perlin_noise()
    
    # Test 2: Step-by-step smoke effect
    test_smoke_steps()
    
    # Test 3: Full smoke effect with different intensities
    analyze_smoke_effect()
    
    print("\n=== DEBUGGING COMPLETE ===")
    print("Check the 'smoke_debug' directory for detailed analysis images.")
    print("If smoke effect is not visible, the issue might be:")
    print("1. Noise generation producing uniform values")
    print("2. Blending weights too low")
    print("3. Clipping removing the effect")
    print("4. Tensor conversion issues")

if __name__ == "__main__":
    main()

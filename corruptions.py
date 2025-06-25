import cv2
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import random
import subprocess
import sys

# Try to import noise module, but provide a fallback if it's not available
try:
    import noise
    NOISE_MODULE_AVAILABLE = True
except ImportError:
    NOISE_MODULE_AVAILABLE = False
    print("Warning: 'noise' module not found, Perlin noise corruptions won't be available.")
    print("To enable full functionality, install with: pip install noise")
    
    # Auto-install noise module if it's not available
    try:
        print("Attempting to install noise module...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "noise"])
        import noise
        NOISE_MODULE_AVAILABLE = True
        print("Successfully installed noise module.")
    except Exception as e:
        print(f"Failed to install noise module: {e}")
        print("Continuing with limited functionality.")

# Define the device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global counter for tracking corruption statistics
corruption_tracker = {"total": 0, "corrupted": 0, "uncorrupted": 0, "debug_count": 0}

def save_debug_image(image_tensor, save_path, title="Image", denorm=True):
    """
    Save a tensor as an image for debugging corruption effects.
    
    Args:
        image_tensor (torch.Tensor): Image tensor to save
        save_path (str): Path where to save the image
        title (str): Title for the plot
        denorm (bool): Whether to apply ImageNet denormalization
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Convert tensor to numpy for visualization
    img = image_tensor.detach().cpu()
    if img.dim() == 5:
        img = img[0, 0]  # Take first batch, first time step
    elif img.dim() == 4:
        img = img[0]     # Take first batch
    
    # Apply ImageNet denormalization if needed
    if denorm and img.shape[0] == 3:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean
    
    # Convert to numpy and ensure proper range
    img_np = img.permute(1, 2, 0).numpy()
    img_np = np.clip(img_np, 0, 1)
    
    # Save the image
    plt.figure(figsize=(8, 6))
    plt.imshow(img_np)
    plt.title(title)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

def add_gaussian_noise(image, mean=0, std=0.5):
    """
    Adds Gaussian noise to a PyTorch image tensor without changing its shape or type.
    
    Args:
        image (torch.Tensor): Input image tensor of shape (C, H, W), (B, C, H, W), or (B, T, C, H, W)
        mean (float): Mean of the Gaussian noise
        std (float): Standard deviation of the Gaussian noise
    
    Returns:
        torch.Tensor: Noisy image tensor with same shape and type as input
    """
    print(f"    🔊 DEBUG: add_gaussian_noise called with mean={mean}, std={std}, image_shape={image.shape}")
    
    # Generate Gaussian noise with same shape
    noise_tensor = torch.randn_like(image, dtype=torch.float32) * std + mean
    noisy_image = image.float() + noise_tensor

    # Clip and convert back to original dtype if needed
    if image.dtype == torch.uint8:
        noisy_image = torch.clamp(noisy_image, 0, 255).to(torch.uint8)
    else:
        noisy_image = torch.clamp(noisy_image, 0, 1)

    return noisy_image

def apply_motion_blur(image, kernel_size=15):
    """
    Applies motion blur to image tensor.
    
    Args:
        image (torch.Tensor): Input image tensor
        kernel_size (int): Size of the motion blur kernel
    
    Returns:
        torch.Tensor: Motion blurred image
    """
    # Check if the input is batched (5D: B, T, C, H, W)
    is_batched = len(image.shape) == 5
    if is_batched:
        batch_size, timesteps, channels, height, width = image.shape
        image = image.view(-1, channels, height, width)  # Reshape to (B*T, C, H, W)
    
    # Handle single image case
    if len(image.shape) == 3:
        image = image.unsqueeze(0)  # Add batch dimension
        single_image = True
    else:
        single_image = False

    # Convert to (H, W, C) format for OpenCV processing
    image_np = image.permute(0, 2, 3, 1).cpu().numpy()  # (B*T, H, W, C)

    # Create a motion blur kernel
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size) / kernel_size

    # Apply motion blur to each image in the batch
    blurred_np = np.array([cv2.filter2D(img, -1, kernel) for img in image_np])

    # Convert back to PyTorch tensor
    blurred_tensor = torch.from_numpy(blurred_np).permute(0, 3, 1, 2).to(image.device).float()  # (B*T, C, H, W)

    # Remove batch dimension if it was added
    if single_image:
        blurred_tensor = blurred_tensor.squeeze(0)
    
    # Reshape back if input was 5D
    if is_batched:
        blurred_tensor = blurred_tensor.view(batch_size, timesteps, channels, height, width)

    return blurred_tensor

def apply_defocus_blur(image, kernel_size=15):
    """
    Applies defocus blur (Gaussian blur) to image tensor.
    
    Args:
        image (torch.Tensor): Input image tensor
        kernel_size (int): Size of the Gaussian blur kernel
    
    Returns:
        torch.Tensor: Defocus blurred image
    """
    is_batched = len(image.shape) == 5
    if is_batched:
        batch_size, timesteps, channels, height, width = image.shape
        image = image.view(-1, channels, height, width)  # Flatten batch & time
    
    # Handle single image case
    if len(image.shape) == 3:
        image = image.unsqueeze(0)  # Add batch dimension
        single_image = True
    else:
        single_image = False

    # Convert to (H, W, C) format for OpenCV
    image_np = image.permute(0, 2, 3, 1).cpu().numpy()  # Shape: (B*T, H, W, C)

    # Apply Gaussian blur to each frame
    blurred_np = np.array([cv2.GaussianBlur(img, (kernel_size, kernel_size), 0) for img in image_np])

    # Convert back to PyTorch tensor
    blurred_tensor = torch.from_numpy(blurred_np).permute(0, 3, 1, 2).to(image.device).float()  # Shape: (B*T, C, H, W)

    # Remove batch dimension if it was added
    if single_image:
        blurred_tensor = blurred_tensor.squeeze(0)
    
    # Reshape back if input was 5D
    if is_batched:
        blurred_tensor = blurred_tensor.view(batch_size, timesteps, channels, height, width)

    return blurred_tensor

def uneven_illumination(image, strength=0.5):
    """
    Applies uneven illumination effect to image tensor.
    
    Args:
        image (torch.Tensor): Input image tensor
        strength (float): Strength of the illumination gradient (0-1)
    
    Returns:
        torch.Tensor: Image with uneven illumination
    """
    # Check if input is 5D (batch + time)
    is_batched = (image.dim() == 5)
    if is_batched:
        b, t, c, h, w = image.shape
        # Flatten (B, T) into one dimension => (B*T, C, H, W)
        image = image.view(-1, c, h, w)
    elif image.dim() == 3:
        # Single image: (C, H, W) -> (1, C, H, W)
        image = image.unsqueeze(0)
        single_image = True
        c, h, w = image.shape[1:]
        b, t = 1, 1
    else:
        single_image = False
        c, h, w = image.shape[1:]
        b, t = 1, 1

    # Convert to (N, H, W, C) for processing
    image_np = image.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
    N = image_np.shape[0]  # number of images/frames

    # Apply uneven illumination to each frame
    result_list = []
    for i in range(N):
        # Get one frame: shape (H, W, C)
        frame = image_np[i]
        h_i, w_i, c_i = frame.shape

        # Create horizontal gradient from (1 - strength) to 1
        gradient = np.linspace(1 - strength, 1, w_i, dtype=np.float32)
        # Tile vertically to match frame height, shape => (H, W, 1)
        gradient = np.tile(gradient, (h_i, 1)).reshape(h_i, w_i, 1)

        # Multiply frame by gradient, then clip to [0, 1]
        illuminated = frame * gradient
        illuminated = np.clip(illuminated, 0, 1)
        
        result_list.append(illuminated)

    # Stack all processed frames back into shape (N, H, W, C)
    result_np = np.stack(result_list, axis=0)

    # Convert to torch => shape (N, C, H, W)
    result_tensor = torch.from_numpy(result_np).permute(0, 3, 1, 2).to(image.device).float()

    # Remove batch dimension if it was added for single image
    if 'single_image' in locals() and single_image:
        result_tensor = result_tensor.squeeze(0)
    
    # Unflatten if originally batched
    if is_batched:
        result_tensor = result_tensor.view(b, t, c, h, w)

    return result_tensor

def generate_perlin_noise(height, width, scale=10, intensity=0.5):
    """
    Generate Perlin noise for smoke effect.
    
    Args:
        height (int): Height of the noise pattern
        width (int): Width of the noise pattern
        scale (float): Scale of the noise pattern
        intensity (float): Intensity of the noise
    
    Returns:
        np.ndarray: Perlin noise pattern
    """
    if not NOISE_MODULE_AVAILABLE:
        # Fallback to random noise if Perlin noise is not available
        perlin_noise = np.random.random((height, width)).astype(np.float32)
    else:
        perlin_noise = np.zeros((height, width), dtype=np.float32)
        for i in range(height):
            for j in range(width):
                perlin_noise[i, j] = noise.pnoise2(i / scale, j / scale, octaves=6)
    
    # Normalize to [0,1] and apply intensity
    perlin_noise = (perlin_noise - perlin_noise.min()) / (perlin_noise.max() - perlin_noise.min())
    perlin_noise = perlin_noise * intensity
    return perlin_noise

def add_smoke_effect(image, intensity=0.7):
    """
    Apply a realistic smoke effect to an image tensor.
    
    Args:
        image (torch.Tensor): Input image tensor
        intensity (float): Intensity of the smoke effect
    
    Returns:
        torch.Tensor: Image with smoke effect applied
    """
    print(f"    💨 DEBUG: add_smoke_effect called with intensity={intensity}, image_shape={image.shape}")
    
    if not isinstance(image, torch.Tensor):
        raise TypeError("Input image must be a PyTorch tensor")
    if intensity is None:
        raise ValueError("Error: 'intensity' must be a valid float value.")

    # Store original device and dtype
    original_device = image.device
    original_dtype = image.dtype
    
    # Keep image on its original device
    image = image.clone()
    is_sequence = False
    single_image = False
    
    if image.dim() == 5:  
        batch_size, seq_len, channels, height, width = image.shape
        image = image.view(batch_size * seq_len, channels, height, width)
        is_sequence = True
    elif image.dim() == 3:
        image = image.unsqueeze(0)  # Add batch dimension
        single_image = True

    if image.dim() == 4:
        batch_size, channels, height, width = image.shape
        image_np = image.permute(0, 2, 3, 1).cpu().numpy()
    else:
        image_np = image.permute(1, 2, 0).cpu().numpy()

    h, w = image_np.shape[-3:-1]
    noise_pattern = generate_perlin_noise(h, w, scale=50, intensity=intensity)
    noise_3ch = np.stack([noise_pattern] * 3, axis=-1)
    noise_3ch = gaussian_filter(noise_3ch, sigma=5)

    if image_np.ndim == 4:
        noise_3ch = np.expand_dims(noise_3ch, axis=0)
        noise_3ch = np.repeat(noise_3ch, batch_size, axis=0)

    assert noise_3ch.shape == image_np.shape, f"Shape mismatch: noise {noise_3ch.shape} vs image {image_np.shape}"
    corrupted = cv2.addWeighted(image_np, 1.0 - intensity, noise_3ch, intensity, 0)
    corrupted = np.clip(corrupted, 0, 1)

    corrupted_tensor = torch.from_numpy(corrupted).permute(0, 3, 1, 2).to(original_device).to(original_dtype)

    if corrupted_tensor.shape[1] != 3:
        corrupted_tensor = corrupted_tensor[:, :3, :, :]

    # Remove batch dimension if it was added for single image
    if single_image:
        corrupted_tensor = corrupted_tensor.squeeze(0)
    
    if is_sequence:
        # Fix: Use original batch_size and seq_len instead of division
        corrupted_tensor = corrupted_tensor.view(batch_size, seq_len, 3, height, width)

    return corrupted_tensor

def random_corrupt(image):
    """
    Applies a single random corruption to an image with a 50% probability.
    Keeps track of how many images are corrupted.
    
    Args:
        image (torch.Tensor): Input image tensor
    
    Returns:
        tuple: (corrupted_image, corruption_name) where corruption_name indicates 
               which corruption was applied or 'none' if no corruption was applied
    """
    print(f"    🎲 DEBUG: random_corrupt called with image_shape={image.shape}")
    
    corruption_methods = [
        (add_gaussian_noise, "gaussian_noise"),
        (apply_motion_blur, "motion_blur"),
        (apply_defocus_blur, "defocus_blur"),
        (uneven_illumination, "uneven_illumination"),
        (add_smoke_effect, "smoke_effect")
    ]

    corruption_tracker["total"] += 1  # Track total processed images
    
    if random.random() < 0.5:  # 50% chance to apply corruption
        corruption_method, corruption_name = random.choice(corruption_methods)
        image = corruption_method(image)
        corruption_tracker["corrupted"] += 1  # Track corrupted images
        print(f"✅ Image CORRUPTED using {corruption_name}")
        applied_corruption = corruption_name
    else:
        corruption_tracker["uncorrupted"] += 1  # Track uncorrupted images
        print("❌ Image left UNCHANGED")
        applied_corruption = "none"
    
    print(f"Total: {corruption_tracker['total']} | Corrupted: {corruption_tracker['corrupted']} | Uncorrupted: {corruption_tracker['uncorrupted']}")
    return image, applied_corruption

def corrupt(image, corruption_type):
    """
    Main corruption function that applies the specified corruption type.
    
    Args:
        image (torch.Tensor): Input image tensor
        corruption_type (str): Type of corruption to apply
    
    Returns:
        torch.Tensor: Corrupted image tensor
    """
    corrupted_image, _ = corrupt_with_info(image, corruption_type)
    return corrupted_image

def corrupt_with_info(image, corruption_type):
    """
    Main corruption function that applies the specified corruption type and returns info.
    
    Args:
        image (torch.Tensor): Input image tensor
        corruption_type (str): Type of corruption to apply
    
    Returns:
        tuple: (corrupted_image, actual_corruption_type) where actual_corruption_type
               indicates the specific corruption applied (useful for random_corruptions)
    """
    # Debug: Track corruption calls during training/testing
    import inspect
    import time
    
    # Get caller information to determine if we're in train/test mode
    frame = inspect.currentframe()
    caller_info = []
    try:
        for i in range(5):  # Check up to 5 frames up the call stack
            frame = frame.f_back
            if frame is None:
                break
            filename = frame.f_code.co_filename
            function_name = frame.f_code.co_name
            line_number = frame.f_lineno
            caller_info.append(f"{filename}:{function_name}:{line_number}")
    except:
        pass
    
    # Determine phase (train/test/val)
    phase = "unknown"
    for info in caller_info:
        if "train" in info.lower():
            phase = "TRAIN"
            break
        elif "test" in info.lower() or "eval" in info.lower():
            phase = "TEST"
            break
        elif "val" in info.lower():
            phase = "VAL"
            break
    
    timestamp = time.strftime("%H:%M:%S")
    print(f"🔧 [{timestamp}] CORRUPTION CALLED - Phase: {phase} | Type: {corruption_type} | Shape: {image.shape}")
    
    # Debug: Save images to check corruption effects
    corruption_tracker["debug_count"] += 1
    debug_dir = "corruption_debug"
    
    if corruption_tracker["debug_count"] <= 10:  # Save first 10 images for debugging
        os.makedirs(debug_dir, exist_ok=True)
        save_debug_image(image, f"{debug_dir}/original_{corruption_tracker['debug_count']:03d}.png", 
                        title=f"Original Image {corruption_tracker['debug_count']}")
    
    actual_corruption_type = corruption_type
    
    print(f"🎯 [{timestamp}] Applying corruption: {corruption_type}")
    
    if corruption_type == 'gaussian_noise':
        print(f"   ➤ Calling add_gaussian_noise()")
        corrupted_image = add_gaussian_noise(image)
    elif corruption_type == 'motion_blur':
        print(f"   ➤ Calling apply_motion_blur()")
        corrupted_image = apply_motion_blur(image)
    elif corruption_type == 'defocus_blur':
        print(f"   ➤ Calling apply_defocus_blur()")
        corrupted_image = apply_defocus_blur(image)
    elif corruption_type == 'uneven_illumination':
        print(f"   ➤ Calling uneven_illumination()")
        corrupted_image = uneven_illumination(image)
    elif corruption_type == 'smoke_effect':
        print(f"   ➤ Calling add_smoke_effect()")
        corrupted_image = add_smoke_effect(image, intensity=0.7)
    elif corruption_type == 'random_corruptions':
        print(f"   ➤ Calling random_corrupt()")
        corrupted_image, actual_corruption_name = random_corrupt(image)
        # For display purposes, combine the base type with the actual corruption
        actual_corruption_type = f"random_corruptions ({actual_corruption_name})"
        print(f"   ➤ Random corruption selected: {actual_corruption_name}")
    elif corruption_type == 'none':
        print(f"   ➤ No corruption applied (none)")
        corrupted_image = image  # No corruption
    else:
        print(f"   ⚠️  WARNING: Unknown corruption type '{corruption_type}', returning original image")
        corrupted_image = image
    
    print(f"✅ [{timestamp}] Corruption '{actual_corruption_type}' completed successfully")
    
    # Save corrupted image for debugging
    if corruption_tracker["debug_count"] <= 10:
        # Clean up the corruption type for filename
        clean_corruption_type = actual_corruption_type.replace(' ', '_').replace('(', '').replace(')', '')
        save_debug_image(corrupted_image, f"{debug_dir}/{clean_corruption_type}_{corruption_tracker['debug_count']:03d}.png", 
                        title=f"{actual_corruption_type.replace('_', ' ').title()} {corruption_tracker['debug_count']}")
    
    return corrupted_image, actual_corruption_type

# Legacy function name for compatibility
def corruption(image, corruption_type):
    """Legacy wrapper for corrupt function."""
    return corrupt(image, corruption_type)

def print_corruption_stats():
    """Print current corruption statistics."""
    total = corruption_tracker["total"]
    corrupted = corruption_tracker["corrupted"]
    uncorrupted = corruption_tracker["uncorrupted"]
    
    if total > 0:
        corruption_rate = (corrupted / total) * 100
        print(f"\n=== Corruption Statistics ===")
        print(f"Total images processed: {total}")
        print(f"Images corrupted: {corrupted} ({corruption_rate:.1f}%)")
        print(f"Images left clean: {uncorrupted} ({100-corruption_rate:.1f}%)")
        print(f"Debug images saved: {min(corruption_tracker['debug_count'], 10)}")
        print("===============================\n")

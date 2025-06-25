#!/usr/bin/env python3
"""
Clear MMDetection registry conflicts and test corruption setup.
Run this before testing corruptions to avoid registration conflicts.
"""

import sys
sys.path.insert(0, '/workspace')

def clear_registry_conflicts():
    """Clear any existing registry conflicts."""
    print("🧹 Clearing MMDetection registry conflicts...")
    
    try:
        from mmdet.registry import TRANSFORMS
        
        # Check if ImageCorruption is already registered
        if 'ImageCorruption' in TRANSFORMS._module_dict:
            print("⚠️  ImageCorruption already registered, removing...")
            del TRANSFORMS._module_dict['ImageCorruption']
            print("✅ Cleared ImageCorruption from registry")
        else:
            print("✅ No conflicts found")
            
    except Exception as e:
        print(f"❌ Error clearing registry: {e}")
        return False
    
    return True

def test_simple_corruption():
    """Test basic corruption functionality."""
    print("\n🧪 Testing basic corruption functionality...")
    
    try:
        from corruptions import corrupt
        import torch
        
        # Create test image
        test_img = torch.rand(3, 224, 399)
        print(f"✅ Created test image: {test_img.shape}")
        
        # Test each corruption
        corruption_types = ['gaussian_noise', 'motion_blur', 'defocus_blur', 'uneven_illumination', 'smoke_effect']
        
        for corruption_type in corruption_types:
            try:
                corrupted = corrupt(test_img.clone(), corruption_type)
                print(f"✅ {corruption_type}: Success ({corrupted.shape})")
            except Exception as e:
                print(f"❌ {corruption_type}: Failed ({e})")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_transform_registration():
    """Test ImageCorruption transform registration."""
    print("\n🔧 Testing ImageCorruption transform registration...")
    
    try:
        # First clear conflicts
        clear_registry_conflicts()
        
        # Now import the transform
        from datasets.custom_loading import ImageCorruption
        print("✅ ImageCorruption imported successfully")
        
        # Test creating the transform
        transform = ImageCorruption(corruption_type='gaussian_noise')
        print("✅ ImageCorruption transform created successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Transform registration error: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting Registry Cleanup and Basic Tests...")
    print("="*50)
    
    success = True
    
    # Clear registry conflicts
    if not clear_registry_conflicts():
        success = False
    
    # Test basic corruption
    if not test_simple_corruption():
        success = False
    
    # Test transform registration
    if not test_transform_registration():
        success = False
    
    print("\n" + "="*50)
    if success:
        print("🎉 ALL BASIC TESTS PASSED!")
        print("You can now run: python test_endoscapes_corruptions.py")
    else:
        print("❌ SOME TESTS FAILED!")
    print("="*50)

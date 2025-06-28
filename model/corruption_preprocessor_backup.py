import torch
import numpy as np
from mmengine.model import BaseDataPreprocessor
from mmengine.registry import MODELS
from mmengine.structures import PixelData

# Import our corruption functions
from corruptions import corrupt

@MODELS.register_module()
class CorruptionDataPreprocessor(BaseDataPreprocessor):
    """
    A data preprocessor that applies corruptions to images.
    
    This preprocessor wraps an existing data preprocessor and applies
    corruption transforms to the input images.
    """
    
    def __init__(self, 
                 base_preprocessor,
                 corruption_type='none',
                 corruption_severity=0.5,
                 apply_during_training=True,
                 apply_during_testing=True,
                 **kwargs):
        super().__init__()
        # Convert the configuration dict to a preprocessor instance if needed
        if isinstance(base_preprocessor, dict):
            self.base_preprocessor = MODELS.build(base_preprocessor)
        else:
            self.base_preprocessor = base_preprocessor
        self.corruption_type = corruption_type
        self.corruption_severity = corruption_severity
        self.apply_during_training = apply_during_training
        self.apply_during_testing = apply_during_testing
        print(f"Initialized CorruptionDataPreprocessor with:")
        print(f"  - Corruption type: {corruption_type}")
        print(f"  - Severity: {corruption_severity}")
        print(f"  - Apply during training: {apply_during_training}")
        print(f"  - Apply during testing: {apply_during_testing}")
    
    def forward(self, data, training=False):
        """Process the data with corruptions."""
        # First, let the base preprocessor do its work
        data = self.base_preprocessor(data, training)
        
        # Determine if we should apply corruption
        should_apply = False
        if self.corruption_type and self.corruption_type != 'none':
            if training and self.apply_during_training:
                should_apply = True
                mode = "TRAINING"
            elif not training and self.apply_during_testing:
                should_apply = True
                mode = "TESTING"
        
        if not should_apply:
            return data
        
        # Apply corruption to inputs
        if isinstance(data, dict):
            # Extract the batch inputs tensor
            if 'inputs' in data and isinstance(data['inputs'], torch.Tensor):
                print(f"🔧 Applying {self.corruption_type} corruption during {mode}")
                # Apply corruption to the preprocessed inputs
                corrupted_inputs = corrupt(data['inputs'], self.corruption_type)
                data['inputs'] = corrupted_inputs
        
        return data
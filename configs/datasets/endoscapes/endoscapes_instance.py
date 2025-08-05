import os
import copy
import sys 
from ipdb import set_trace
from corruptions import corrupt
import numpy as np
from mmdet.registry import TRANSFORMS

# Add corruption support
sys.path.append('/workspace')

_base_ = os.path.expandvars('$MMDETECTION/configs/_base_/datasets/coco_instance.py')
custom_imports = dict(imports=['datasets.custom_loading'], allow_failed_imports=False)

# Get corruption parameter
def get_corruption_arg():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--corruption', type=str, default='none')
    args, _ = parser.parse_known_args()
    return args.corruption

corruption_type = get_corruption_arg()

# Register custom corruption transform
@TRANSFORMS.register_module()
class CorruptionTransform:
    def __init__(self, corruption_type='none', severity=1):
        self.corruption_type = corruption_type
        self.severity = severity
    
    def __call__(self, results):
        # set_trace()  # Commented out to prevent YAPF formatting errors
        if self.corruption_type == 'none':
            return results
            
        img = results['img']
        
        # Convert to torch tensor
        import torch
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        # Apply corruption
        corrupted_tensor = corrupt(img_tensor, self.corruption_type)
        
        # Convert back to numpy
        corrupted_np = corrupted_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        corrupted_np = (corrupted_np * 255.0).astype(np.uint8)
        
        results['img'] = corrupted_np
        return results
    
# Modify dataset related settings

data_root='data/mmdet_datasets/endoscapes'
metainfo = {
    'classes': ('cystic_plate', 'calot_triangle', 'cystic_artery', 'cystic_duct',
        'gallbladder', 'tool'),
    'palette': [(255, 255, 100), (102, 178, 255), (255, 0, 0), (0, 102, 51), (51, 255, 103), (255, 151, 53)]
}

rand_aug_surg = [
        [dict(type='ShearX', level=8)],
        [dict(type='ShearY', level=8)],
        [dict(type='Rotate', level=8)],
        [dict(type='TranslateX', level=8)],
        [dict(type='TranslateY', level=8)],
        [dict(type='AutoContrast', level=8)],
        [dict(type='Equalize', level=8)],
        [dict(type='Contrast', level=8)],
        [dict(type='Color', level=8)],
        [dict(type='Brightness', level=8)],
        [dict(type='Sharpness', level=8)],
]

train_pipeline = [
        dict(type='LoadImageFromFile'), #loads raw image, store as img in the dict
        dict(type='CorruptionTransform', corruption_type=corruption_type, severity=1),  # 🚀 CORRUPTION ADDED
        dict(type='LoadAnnotationsWithDS',
            with_bbox=True,
            with_mask=True,
        ),
        dict(
            type='Resize',
            scale=(399, 224),
            keep_ratio=True,
        ),
        dict(
            type='RandomFlip',
            prob=0.5,
        ),
        dict(
            type='RandAugment',
            aug_space=rand_aug_surg,
        ),
        dict(
            type='Color',
            min_mag = 0.6,
            max_mag = 1.4,
        ),
        #dict(
        #    type='RandomErasing',
        #    n_patches=(0, 1),
        #    ratio=(0.3, 1),
        #),
        dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
        dict(type='PackDetInputs',
            meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
                'flip', 'flip_direction', 'homography_matrix', 'ds', 'is_det_keyframe', 'video_id')
        ),
]

eval_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(
            type='Resize',
            scale=(399, 224),
            keep_ratio=True,
        ),
        dict(type='LoadAnnotationsWithDS',
            with_bbox=True,
            with_mask=True),
        dict(
            type='PackDetInputs',
            meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
                'ds', 'is_det_keyframe', 'video_id'),
        ),
]

train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type='CocoDatasetWithDS',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='train/annotation_coco.json',
        data_prefix=dict(img='train/'),
        pipeline=train_pipeline,
    ),
    batch_sampler=dict(drop_last=True),
)

train_eval_dataloader = copy.deepcopy(_base_.val_dataloader)
train_eval_dataloader['dataset'].update(dict(
        type='CocoDatasetWithDS',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='train/annotation_coco.json',
        data_prefix=dict(img='train/'),
        pipeline=eval_pipeline,
    )
)

val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type='CocoDatasetWithDS',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='val/annotation_coco.json',
        data_prefix=dict(img='val/'),
        pipeline=eval_pipeline))

test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type='CocoDatasetWithDS',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='test/annotation_coco.json',
        data_prefix=dict(img='test/'),
        pipeline=eval_pipeline))

# metric
val_evaluator = dict(ann_file=os.path.join(data_root, 'val/annotation_coco.json'), format_only=False,)
test_evaluator = dict(ann_file=os.path.join(data_root, 'test/annotation_coco.json'), format_only=False,)
evaluation = dict(metric=['bbox', 'segm'])

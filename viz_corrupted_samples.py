#!/usr/bin/env python
# viz_corrupted_samples.py
# --------------------------------------------------------------
# Show a handful of images *after* the full EndoScapes pipeline
# (including your new AddGaussianNoise / DefocusBlur, etc.)
# --------------------------------------------------------------

import copy
import matplotlib.pyplot as plt
import numpy as np
import torch

from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS
# NEW ───────────────────────────────────────────────────────────────
import datasets.custom_loading            # registers LoadAnnotationsWithDS
# ────────────────────────────────────────────────────────────────────

cfg = Config.fromfile('configs/datasets/endoscapes/endoscapes_instance.py')
train_dataset_cfg = cfg.train_dataloader['dataset']
train_dataset = DATASETS.build(train_dataset_cfg)

# 2. ImageNet mean / std used in the pipeline
mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
std  = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)

def tensor_to_rgb8(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) float tensor in [0,1] → uint8 HWC RGB."""
    t = t.float().cpu().numpy()
    t = t * std + mean
    t = np.clip(t, 0, 1)
    return (t * 255).astype(np.uint8).transpose(1, 2, 0)

# 3. Visualise a few samples
NUM = 4
for i in range(NUM):
    data = train_dataset[i]                    # full pipeline already applied
    img_tensor = data.get('inputs', data.get('img'))  # mmdet ≥3 uses 'inputs'
    img = tensor_to_rgb8(img_tensor)

    plt.figure()          # one figure per sample (no sub-plots)
    plt.imshow(img)
    plt.axis('off')
    plt.title(f'Corrupted sample #{i}')
    plt.show()

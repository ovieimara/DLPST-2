"""
Transform pipeline utilities for medical image segmentation.
"""
import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd,
    ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandFlipd, RandRotated, RandZoomd,
    EnsureTyped, ToTensord, Activations, AsDiscrete,
    RandAdjustContrastd, RandShiftIntensityd, RandGaussianNoised,
    KeepLargestConnectedComponent, RemoveSmallObjects, FillHoles,
    SpatialPadd, CenterSpatialCropd # Included to show full context for val_transforms
)
try:
    import skimage.measure # <-- Here it is!
except ImportError:
    print("CRITICAL ERROR: Scikit-image (skimage) is not installed. It is required for post-processing.")


def get_train_transforms(config: dict) -> Compose:
    """
    Creates training transforms with data augmentation.
    """
    model_cfg = config['model']
    data_cfg = config['data']
    aug_cfg = config['augmentation']
    
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(
            keys=["image", "label"], 
            pixdim=model_cfg['spacing'], 
            mode=("bilinear", "nearest")
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_cfg['intensity_window']['a_min'],
            a_max=data_cfg['intensity_window']['a_max'],
            b_min=data_cfg['intensity_window']['b_min'],
            b_max=data_cfg['intensity_window']['b_max'],
            clip=True
        ),
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
            allow_smaller=True,
            k_divisible=model_cfg['roi_size']
        ),
        EnsureTyped(keys=["label"], dtype=torch.uint8),
        
        # Random patch extraction - samples patches with foreground/background ratio
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=model_cfg['roi_size'],
            pos=aug_cfg['patch_sampling']['pos'],
            neg=aug_cfg['patch_sampling']['neg'],
            num_samples=aug_cfg['patch_sampling']['num_samples'],
            image_key="image",
            image_threshold=0,
        ),
        
        # Spatial augmentations
        RandFlipd(
            keys=["image", "label"],
            prob=aug_cfg['flip_prob'],
            spatial_axis=0
        ),
        RandFlipd(
            keys=["image", "label"],
            prob=aug_cfg['flip_prob'],
            spatial_axis=1
        ),
        RandFlipd(
            keys=["image", "label"],
            prob=aug_cfg['flip_prob'],
            spatial_axis=2
        ),
        RandRotated(
            keys=["image", "label"],
            range_x=aug_cfg['rotation_range'][1],
            range_y=aug_cfg['rotation_range'][1],
            range_z=aug_cfg['rotation_range'][1],
            prob=aug_cfg['rotation_prob'],
            keep_size=True
        ),
        RandZoomd(
            keys=["image", "label"],
            prob=aug_cfg['zoom_prob'],
            min_zoom=aug_cfg['zoom_range'][0],
            max_zoom=aug_cfg['zoom_range'][1],
            keep_size=True
        ),
        
        # Intensity augmentations
        RandShiftIntensityd(
            keys=["image"],
            offsets=aug_cfg['shift_intensity_offset'],
            prob=aug_cfg['shift_intensity_prob']
        ),
        RandAdjustContrastd(
            keys=["image"],
            prob=aug_cfg['adjust_contrast_prob'],
            gamma=aug_cfg['contrast_gamma_range']
        ),
        RandGaussianNoised(
            keys=["image"],
            prob=aug_cfg['gaussian_noise_prob'],
            mean=0,
            std=aug_cfg['gaussian_noise_std']
        ),
        
        EnsureTyped(keys=["image", "label"]),
        ToTensord(keys=["image", "label"]),
    ]
    
    return Compose(transforms)


def get_val_transforms(config: dict) -> Compose:
    """
    Creates validation transforms without augmentation, guaranteeing fixed size.
    """
    model_cfg = config['model']
    data_cfg = config['data']
    roi_size = model_cfg['roi_size']
    
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(
            keys=["image", "label"],
            pixdim=model_cfg['spacing'],
            mode=("bilinear", "nearest")
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_cfg['intensity_window']['a_min'],
            a_max=data_cfg['intensity_window']['a_max'],
            b_min=data_cfg['intensity_window']['b_min'],
            b_max=data_cfg['intensity_window']['b_max'],
            clip=True
        ),
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
            allow_smaller=True,
            k_divisible=roi_size
        ),
        
        # GUARANTEE Fixed Input Size for SwinUNETR
        SpatialPadd(keys=["image", "label"], spatial_size=roi_size),
        CenterSpatialCropd(keys=["image", "label"], roi_size=roi_size),
        
        EnsureTyped(keys=["image", "label"]),
        ToTensord(keys=["image", "label"]),
    ]
    
    return Compose(transforms)


def get_post_processing_transforms(config: dict) -> tuple:
    """
    Creates post-processing transforms for predictions and labels.
    """
    postproc_cfg = config['postprocessing']
    num_classes = config['model']['num_classes']
    
    # --- Prediction Chain for Filtering (FIXED for KLCC stability) ---
    filtering_chain = [
        # Step 1: Softmax activation (converts logits to probabilities)
        Activations(softmax=True),
        # Step 2: Convert to discrete mask (single channel, 0 or 1)
        AsDiscrete(argmax=True), 
        # Step 3: Ensure data type is correct for morphological operations (integer)
        # This is CRITICAL for stabilizing KeepLargestConnectedComponent.
        # Note: We must run this on a dictionary, but since we run it in the main 
        # script's validation loop on a list of tensors, we rely on MONAI's 
        # internal tensor handling for simple Compose objects.
        
        # Step 4: Keep Largest Component (The previously problematic step)
        KeepLargestConnectedComponent(
            applied_labels=postproc_cfg['applied_labels'],
            is_onehot=False # Operate on the single-channel mask (0, 1, ...)
        ),
        # Step 5: Remove small noise
        RemoveSmallObjects(
            min_size=postproc_cfg['min_object_size'],
            connectivity=postproc_cfg['connectivity']
        ),
        # Step 6: Fill small holes
        FillHoles(applied_labels=postproc_cfg['applied_labels']),
        
        # Step 7: Final step for metric - Convert back to ONE-HOT format
        # DiceMetric expects the prediction to be one-hot if the label is one-hot.
        AsDiscrete(to_onehot=num_classes)
    ]
    
    post_pred = Compose(filtering_chain)

    # 2. Transform for labels (remains the same: one-hot for metric)
    post_label = AsDiscrete(to_onehot=num_classes)
    
    return post_pred, post_label

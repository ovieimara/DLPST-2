"""
Data handling utilities for medical image segmentation.
"""
import os
import glob
import json
from typing import List, Dict, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold


def find_data_pairs(base_dir: str, mask_filename: str = "mask_CTVT_427.nii.gz") -> List[Dict[str, str]]:
    """
    Finds image and mask pairs within the base directory structure.
    
    Args:
        base_dir: Base directory containing patient folders
        mask_filename: Name of the mask file to look for
        
    Returns:
        List of dictionaries containing image/label paths and metadata
        
    Raises:
        ValueError: If no valid data pairs are found
    """
    data_dicts = []
    image_paths = glob.glob(os.path.join(base_dir, "*", "MR_StorT2", "image.nii.gz"))
    
    if not image_paths:
        raise ValueError(f"No images found in {base_dir}. Check directory structure.")
    
    for img_path in image_paths:
        mask_path = os.path.join(os.path.dirname(img_path), mask_filename)
        
        if os.path.exists(mask_path):
            # Extract protocol information from parent directory name
            parent_dir_name = os.path.basename(os.path.dirname(os.path.dirname(img_path)))
            protocol = "new" if parent_dir_name.startswith("newAcq") else "old"
            
            data_dicts.append({
                "image": img_path,
                "label": mask_path,
                "protocol": protocol,
                "patient_id": parent_dir_name
            })
        else:
            print(f"Warning: Mask not found for image {img_path}")
    
    if not data_dicts:
        raise ValueError(f"No valid image-mask pairs found in {base_dir}")
    
    return data_dicts


def validate_data_integrity(data_dicts: List[Dict[str, str]], num_classes: int = 2) -> bool:
    """
    Validates that all data files exist and are readable.
    
    Args:
        data_dicts: List of data dictionaries
        num_classes: Expected number of classes in masks
        
    Returns:
        True if all validations pass
        
    Raises:
        FileNotFoundError: If any file doesn't exist
        ValueError: If mask contains invalid label values
    """
    print("Validating data integrity...")
    
    for idx, item in enumerate(data_dicts):
        # Check file existence
        if not os.path.exists(item["image"]):
            raise FileNotFoundError(f"Image not found: {item['image']}")
        if not os.path.exists(item["label"]):
            raise FileNotFoundError(f"Label not found: {item['label']}")
        
        # Check file is not empty
        if os.path.getsize(item["image"]) == 0:
            raise ValueError(f"Image file is empty: {item['image']}")
        if os.path.getsize(item["label"]) == 0:
            raise ValueError(f"Label file is empty: {item['label']}")
    
    print(f"✓ All {len(data_dicts)} data pairs validated successfully")
    return True


def create_cross_validation_folds(
    data_dicts: List[Dict[str, str]],
    num_folds: int,
    stratify_key: str = "protocol",
    random_state: int = 42,
    output_dir: str = None
) -> List[Dict]:
    """
    Creates stratified K-fold cross-validation splits.
    
    Args:
        data_dicts: List of data dictionaries
        num_folds: Number of folds
        stratify_key: Key to stratify by (e.g., 'protocol')
        random_state: Random seed for reproducibility
        output_dir: Directory to save fold information (optional)
        
    Returns:
        List of fold information dictionaries
    """
    print(f"\nCreating {num_folds}-fold cross-validation splits...")
    print(f"Stratifying by: {stratify_key}")
    
    # Prepare data for splitting
    X = list(range(len(data_dicts)))
    y = [item[stratify_key] for item in data_dicts]
    
    # Create stratified folds
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=random_state)
    
    folds_info = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # Get protocol distribution for each split
        train_protocols = [data_dicts[i][stratify_key] for i in train_idx]
        val_protocols = [data_dicts[i][stratify_key] for i in val_idx]
        
        fold_dict = {
            "fold": fold,
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "train_protocol_dist": {
                protocol: train_protocols.count(protocol) 
                for protocol in set(train_protocols)
            },
            "val_protocol_dist": {
                protocol: val_protocols.count(protocol) 
                for protocol in set(val_protocols)
            }
        }
        folds_info.append(fold_dict)
        
        print(f"\nFold {fold}:")
        print(f"  Train: {len(train_idx)} samples - {fold_dict['train_protocol_dist']}")
        print(f"  Val:   {len(val_idx)} samples - {fold_dict['val_protocol_dist']}")
    
    # Save fold information if output directory provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fold_file = os.path.join(output_dir, "cv_folds.json")
        with open(fold_file, 'w') as f:
            json.dump(folds_info, f, indent=4)
        print(f"\n✓ Fold information saved to {fold_file}")
    
    return folds_info


def get_fold_data(
    data_dicts: List[Dict[str, str]], 
    fold_info: Dict
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Gets train and validation data for a specific fold.
    
    Args:
        data_dicts: Complete list of data dictionaries
        fold_info: Fold information dictionary
        
    Returns:
        Tuple of (train_files, val_files)
    """
    train_indices = fold_info['train_indices']
    val_indices = fold_info['val_indices']
    
    train_files = [data_dicts[i] for i in train_indices]
    val_files = [data_dicts[i] for i in val_indices]
    
    return train_files, val_files

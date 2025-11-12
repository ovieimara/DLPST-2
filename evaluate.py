"""
Test set evaluation script for trained models.
Loads best models from each fold and evaluates on test data.
"""
import os
import sys
import yaml
import argparse
import json
from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader
from monai.data import Dataset
from monai.networks.nets import SwinUNETR
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.data import write_nifti
import pandas as pd

# Add utils to path
sys.path.append(os.path.dirname(__file__))
from utils.data_utils import find_data_pairs, validate_data_integrity
from utils.transforms import get_val_transforms, get_post_processing_transforms


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(
    checkpoint_path: str,
    config: dict,
    device: torch.device
) -> torch.nn.Module:
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Configuration dictionary
        device: Device to load model to
        
    Returns:
        Loaded model in eval mode
    """
    print(f"Loading model from {checkpoint_path}")
    
    model_cfg = config['model']
    model = SwinUNETR(
        img_size=model_cfg['roi_size'],
        in_channels=1,
        out_channels=model_cfg['num_classes'],
        feature_size=model_cfg['feature_size'],
        use_checkpoint=False  # Disable during inference
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print(f"✓ Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        if 'best_metric' in checkpoint:
            print(f"  Best validation Dice: {checkpoint['best_metric']:.4f}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ Model loaded")
    
    model.eval()
    return model


def evaluate_single_fold(
    fold_id: int,
    test_files: List[Dict],
    config: dict,
    device: torch.device,
    save_predictions: bool = False,
    output_dir: str = None
) -> Dict:
    """
    Evaluate a single fold on test data.
    
    Args:
        fold_id: Fold number
        test_files: List of test data dictionaries
        config: Configuration dictionary
        device: Device to run on
        save_predictions: Whether to save prediction NIfTI files
        output_dir: Directory to save predictions
        
    Returns:
        Dictionary with evaluation results
    """
    print(f"\n{'='*60}")
    print(f"Evaluating Fold {fold_id}")
    print(f"{'='*60}")
    
    # Load model
    checkpoint_path = os.path.join(
        config['data']['output_dir'],
        f"best_model_fold_{fold_id}.pt"
    )
    
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        return None
    
    model = load_model(checkpoint_path, config, device)
    
    # Create data loader
    print("\nPreparing test data...")
    test_transforms = get_val_transforms(config)
    test_ds = Dataset(data=test_files, transform=test_transforms)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config['system']['num_workers'],
        pin_memory=config['system']['pin_memory']
    )
    
    print(f"✓ Test samples: {len(test_files)}")
    
    # Setup metrics and post-processing
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
    post_pred, _ = get_post_processing_transforms(config)
    
    model_cfg = config['model']
    inf_cfg = config['inference']
    
    # Create output directory for predictions
    if save_predictions and output_dir:
        pred_dir = os.path.join(output_dir, f"predictions_fold_{fold_id}")
        os.makedirs(pred_dir, exist_ok=True)
        print(f"✓ Saving predictions to: {pred_dir}")
    
    # Evaluation loop
    print("\nRunning inference...")
    all_dice_scores = []
    per_sample_results = []
    
    with torch.no_grad():
        for idx, test_data in enumerate(test_loader):
            test_images = test_data["image"].to(device)
            test_labels = test_data["label"].to(device)
            
            # Get patient ID for saving
            patient_id = test_data.get("patient_id", [f"sample_{idx}"])[0]
            
            # Sliding window inference
            with torch.cuda.amp.autocast(enabled=config['system']['use_amp']):
                test_outputs = sliding_window_inference(
                    inputs=test_images,
                    roi_size=model_cfg['roi_size'],
                    sw_batch_size=inf_cfg['sw_batch_size'],
                    predictor=model,
                    overlap=inf_cfg['overlap'],
                    mode=inf_cfg['mode'],
                    device=device
                )
            
            # Post-process predictions
            test_outputs_processed = [post_pred(pred) for pred in test_outputs]
            
            # Compute Dice score
            dice_metric(y_pred=test_outputs_processed, y=test_labels)
            batch_dice = dice_metric.aggregate().item()
            dice_metric.reset()
            
            all_dice_scores.append(batch_dice)
            per_sample_results.append({
                "patient_id": patient_id,
                "dice_score": batch_dice
            })
            
            print(f"  [{idx+1}/{len(test_loader)}] {patient_id}: Dice = {batch_dice:.4f}")
            
            # Save predictions if requested
            if save_predictions and output_dir:
                pred_np = test_outputs_processed[0].cpu().numpy()
                output_file = os.path.join(pred_dir, f"{patient_id}_pred.nii.gz")
                
                # Get affine from original image if available
                try:
                    affine = test_data.get("image_meta_dict", {}).get("affine", [np.eye(4)])[0]
                    if isinstance(affine, torch.Tensor):
                        affine = affine.cpu().numpy()
                except:
                    affine = np.eye(4)
                
                write_nifti(
                    pred_np,
                    output_file,
                    affine=affine,
                    target_affine=None,
                    output_dtype=np.uint8
                )
    
    # Calculate statistics
    mean_dice = np.mean(all_dice_scores)
    std_dice = np.std(all_dice_scores)
    median_dice = np.median(all_dice_scores)
    min_dice = np.min(all_dice_scores)
    max_dice = np.max(all_dice_scores)
    
    results = {
        "fold": fold_id,
        "num_samples": len(test_files),
        "mean_dice": float(mean_dice),
        "std_dice": float(std_dice),
        "median_dice": float(median_dice),
        "min_dice": float(min_dice),
        "max_dice": float(max_dice),
        "per_sample": per_sample_results
    }
    
    print(f"\n{'='*60}")
    print(f"Fold {fold_id} Results:")
    print(f"  Mean Dice:   {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"  Median Dice: {median_dice:.4f}")
    print(f"  Range:       [{min_dice:.4f}, {max_dice:.4f}]")
    print(f"{'='*60}")
    
    return results


def evaluate_ensemble(
    test_files: List[Dict],
    config: dict,
    num_folds: int,
    device: torch.device,
    save_predictions: bool = False,
    output_dir: str = None
) -> Dict:
    """
    Evaluate using ensemble of all folds.
    
    Args:
        test_files: List of test data dictionaries
        config: Configuration dictionary
        num_folds: Number of folds to ensemble
        device: Device to run on
        save_predictions: Whether to save ensemble predictions
        output_dir: Directory to save predictions
        
    Returns:
        Dictionary with ensemble results
    """
    print(f"\n{'='*60}")
    print(f"Evaluating Ensemble (All {num_folds} Folds)")
    print(f"{'='*60}")
    
    # Load all models
    models = []
    for fold_id in range(num_folds):
        checkpoint_path = os.path.join(
            config['data']['output_dir'],
            f"best_model_fold_{fold_id}.pt"
        )
        
        if not os.path.exists(checkpoint_path):
            print(f"⚠️  Skipping fold {fold_id} - checkpoint not found")
            continue
        
        model = load_model(checkpoint_path, config, device)
        models.append(model)
    
    if not models:
        print("❌ No models found for ensemble")
        return None
    
    print(f"✓ Loaded {len(models)} models for ensemble")
    
    # Create data loader
    test_transforms = get_val_transforms(config)
    test_ds = Dataset(data=test_files, transform=test_transforms)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config['system']['num_workers']
    )
    
    # Setup metrics
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
    post_pred, _ = get_post_processing_transforms(config)
    
    model_cfg = config['model']
    inf_cfg = config['inference']
    
    # Create output directory
    if save_predictions and output_dir:
        pred_dir = os.path.join(output_dir, "predictions_ensemble")
        os.makedirs(pred_dir, exist_ok=True)
        print(f"✓ Saving ensemble predictions to: {pred_dir}")
    
    # Evaluation loop
    print("\nRunning ensemble inference...")
    all_dice_scores = []
    per_sample_results = []
    
    with torch.no_grad():
        for idx, test_data in enumerate(test_loader):
            test_images = test_data["image"].to(device)
            test_labels = test_data["label"].to(device)
            patient_id = test_data.get("patient_id", [f"sample_{idx}"])[0]
            
            # Collect predictions from all models
            ensemble_preds = []
            for model in models:
                with torch.cuda.amp.autocast(enabled=config['system']['use_amp']):
                    pred = sliding_window_inference(
                        inputs=test_images,
                        roi_size=model_cfg['roi_size'],
                        sw_batch_size=inf_cfg['sw_batch_size'],
                        predictor=model,
                        overlap=inf_cfg['overlap'],
                        mode=inf_cfg['mode'],
                        device=device
                    )
                ensemble_preds.append(pred)
            
            # Average predictions
            ensemble_output = torch.mean(torch.stack(ensemble_preds), dim=0)
            
            # Post-process
            ensemble_processed = [post_pred(pred) for pred in ensemble_output]
            
            # Compute Dice
            dice_metric(y_pred=ensemble_processed, y=test_labels)
            batch_dice = dice_metric.aggregate().item()
            dice_metric.reset()
            
            all_dice_scores.append(batch_dice)
            per_sample_results.append({
                "patient_id": patient_id,
                "dice_score": batch_dice
            })
            
            print(f"  [{idx+1}/{len(test_loader)}] {patient_id}: Dice = {batch_dice:.4f}")
            
            # Save ensemble predictions
            if save_predictions and output_dir:
                pred_np = ensemble_processed[0].cpu().numpy()
                output_file = os.path.join(pred_dir, f"{patient_id}_pred.nii.gz")
                
                try:
                    affine = test_data.get("image_meta_dict", {}).get("affine", [np.eye(4)])[0]
                    if isinstance(affine, torch.Tensor):
                        affine = affine.cpu().numpy()
                except:
                    affine = np.eye(4)
                
                write_nifti(pred_np, output_file, affine=affine, output_dtype=np.uint8)
    
    # Calculate statistics
    mean_dice = np.mean(all_dice_scores)
    std_dice = np.std(all_dice_scores)
    median_dice = np.median(all_dice_scores)
    min_dice = np.min(all_dice_scores)
    max_dice = np.max(all_dice_scores)
    
    results = {
        "ensemble": True,
        "num_models": len(models),
        "num_samples": len(test_files),
        "mean_dice": float(mean_dice),
        "std_dice": float(std_dice),
        "median_dice": float(median_dice),
        "min_dice": float(min_dice),
        "max_dice": float(max_dice),
        "per_sample": per_sample_results
    }
    
    print(f"\n{'='*60}")
    print(f"Ensemble Results ({len(models)} models):")
    print(f"  Mean Dice:   {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"  Median Dice: {median_dice:.4f}")
    print(f"  Range:       [{min_dice:.4f}, {max_dice:.4f}]")
    print(f"{'='*60}")
    
    return results


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate trained models on test set")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Evaluate specific fold only (default: evaluate all folds + ensemble)"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save prediction NIfTI files"
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Evaluate using ensemble of all folds"
    )
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    print("\n" + "="*60)
    print("Test Set Evaluation")
    print("="*60)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Find test data
    print("\nFinding test data...")
    try:
        test_data = find_data_pairs(
            config['data']['test_dir'],
            config['data']['mask_filename']
        )
        print(f"✓ Found {len(test_data)} test samples")
        
        validate_data_integrity(test_data, config['model']['num_classes'])
        
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return
    
    # Prepare output directory
    output_dir = config['data']['output_dir']
    results_dir = os.path.join(output_dir, "test_results")
    os.makedirs(results_dir, exist_ok=True)
    
    all_results = []
    
    # Evaluate specific fold or all folds
    if args.fold is not None:
        # Single fold evaluation
        results = evaluate_single_fold(
            args.fold, test_data, config, device,
            args.save_predictions, results_dir
        )
        if results:
            all_results.append(results)
    else:
        # Evaluate all folds
        num_folds = config['cross_validation']['num_folds']
        for fold_id in range(num_folds):
            results = evaluate_single_fold(
                fold_id, test_data, config, device,
                args.save_predictions, results_dir
            )
            if results:
                all_results.append(results)
        
        # Ensemble evaluation
        if args.ensemble and len(all_results) > 1:
            ensemble_results = evaluate_ensemble(
                test_data, config, num_folds, device,
                args.save_predictions, results_dir
            )
            if ensemble_results:
                all_results.append(ensemble_results)
    
    # Save results
    if all_results:
        # Save detailed results as JSON
        results_file = os.path.join(results_dir, "test_results.json")
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=4)
        print(f"\n✓ Detailed results saved to: {results_file}")
        
        # Create summary DataFrame
        summary_data = []
        for res in all_results:
            if res.get('ensemble'):
                fold_name = f"Ensemble ({res['num_models']} models)"
            else:
                fold_name = f"Fold {res['fold']}"
            
            summary_data.append({
                'Fold': fold_name,
                'N': res['num_samples'],
                'Mean Dice': f"{res['mean_dice']:.4f}",
                'Std': f"{res['std_dice']:.4f}",
                'Median': f"{res['median_dice']:.4f}",
                'Min': f"{res['min_dice']:.4f}",
                'Max': f"{res['max_dice']:.4f}"
            })
        
        df = pd.DataFrame(summary_data)
        
        # Save as CSV
        csv_file = os.path.join(results_dir, "test_summary.csv")
        df.to_csv(csv_file, index=False)
        print(f"✓ Summary saved to: {csv_file}")
        
        # Print summary table
        print("\n" + "="*60)
        print("Test Results Summary")
        print("="*60)
        print(df.to_string(index=False))
        print("="*60)
        
        # Calculate cross-fold statistics (excluding ensemble)
        fold_results = [r for r in all_results if not r.get('ensemble')]
        if len(fold_results) > 1:
            fold_dices = [r['mean_dice'] for r in fold_results]
            print(f"\nCross-fold statistics:")
            print(f"  Mean ± Std: {np.mean(fold_dices):.4f} ± {np.std(fold_dices):.4f}")
            print(f"  Range: [{np.min(fold_dices):.4f}, {np.max(fold_dices):.4f}]")
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()

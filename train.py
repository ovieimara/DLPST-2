"""
Main training script for medical image segmentation using SwinUNETR.
Implements k-fold cross-validation with proper error handling and checkpointing.
"""
import os
import sys
import yaml
import argparse
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from monai.data import Dataset, list_data_collate, decollate_batch
from monai.networks.nets import SwinUNETR
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
try:
    import skimage.measure # <-- Here it is!
except ImportError:
    print("CRITICAL ERROR: Scikit-image (skimage) is not installed. It is required for post-processing.")

# --- Module Imports (Assumed to be in the same root directory as main.py) ---
# Add utils to path (required for import)
sys.path.append(os.path.dirname(__file__))

# Import utilities
from utils.data_utils import (
    find_data_pairs, validate_data_integrity,
    create_cross_validation_folds, get_fold_data
)
from utils.transforms import (
    get_train_transforms, get_val_transforms,
    get_post_processing_transforms
)
from utils.training_utils import (
    EarlyStopping, CheckpointManager,
    setup_optimizer_and_scheduler,
    initialize_wandb, log_metrics, finalize_wandb
)

# Import loss functions (Note: We assume loss_functions.py is available)
try:
    from loss_functions import get_loss_function
    LOSS_AVAILABLE = True
except ImportError:
    print("Warning: loss_functions.py not found, using default Dice loss")
    from monai.losses import DiceLoss
    LOSS_AVAILABLE = False
# ----------------------------------------------------------------------------


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def _load_pretrained_weights(model: nn.Module, config: dict, device: torch.device):
    """
    Robustly loads pretrained weights, handling shape mismatches for the 
    first (in_channels) and last (out_channels) layers.
    """
    pretrained_path = config['checkpointing'].get('pretrained_path')
    if not pretrained_path or not os.path.exists(pretrained_path):
        return

    print(f"\nLoading pretrained weights from {pretrained_path}")
    
    try:
        pretrained = torch.load(pretrained_path, map_location=device)
        state_dict = pretrained.get('state_dict', pretrained)
        
        filtered_state_dict = {}
        model_dict = model.state_dict()
        
        # Filter weights based on shape matching
        for k, v in state_dict.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                filtered_state_dict[k] = v
            else:
                # Log skipped weights (typically the first and last convolutional layers)
                print(f"Skipping weight {k} due to shape mismatch: {v.shape} vs {model_dict.get(k, 'N/A')}")
        
        load_result = model.load_state_dict(filtered_state_dict, strict=False)
        print(f"✓ Pretrained weights loaded successfully (Filtered)")
        if load_result.missing_keys:
             print(f"Missing keys (Expected): {len(load_result.missing_keys)} (e.g., final output layer)")
    
    except Exception as e:
        print(f"Warning: Failed to load pretrained weights: {e}")
        print("Starting from scratch...")


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    loss_function: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int
) -> float:
    """Train for one epoch with AMP and Gradient Accumulation."""
    model.train()
    epoch_loss = 0.0
    step = 0
    
    train_cfg = config['training']
    accum_steps = train_cfg['accumulation_steps']
    max_grad_norm = train_cfg['max_grad_norm']
    
    optimizer.zero_grad()
    use_amp = config['system']['use_amp']
    
    for batch_idx, batch_data in enumerate(train_loader):
        step += 1
        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)
        
        # Forward pass with AMP
        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(inputs)
            # Loss is scaled by accumulation steps
            loss = loss_function(outputs, labels) / accum_steps
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Update weights every accum_steps
        if (step % accum_steps == 0) or (step == len(train_loader)):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Recalculate true loss for logging
        batch_loss = loss.item() * accum_steps 
        epoch_loss += batch_loss
        
        if step % config['logging']['log_interval'] == 0:
            print(f"  Step {step}/{len(train_loader)}, Loss: {batch_loss:.4f}")
    
    epoch_loss /= step
    return epoch_loss


from monai.data import decollate_batch # Ensure this is imported

from monai.data import decollate_batch # Ensure this is imported

def validate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    dice_metric: DiceMetric,
    device: torch.device,
    config: dict,
    post_pred,
    post_label,
    epoch: int
) -> float:
    """
    Validate the model with robust decollation and correct metric usage.
    """
    model.eval()
    dice_metric.reset()
    
    model_cfg = config['model']
    inf_cfg = config['inference']
    
    # We know val_batch_size is 1 from the config, simplifying label handling
    
    with torch.no_grad():
        for val_idx, val_data in enumerate(val_loader):
            val_images = val_data["image"].to(device)
            val_labels = val_data["label"].to(device)
            
            # Inference with sliding window
            with torch.cuda.amp.autocast(enabled=config['system']['use_amp']):
                val_outputs = sliding_window_inference(
                    inputs=val_images,
                    roi_size=model_cfg['roi_size'],
                    sw_batch_size=inf_cfg['sw_batch_size'],
                    predictor=model,
                    overlap=inf_cfg['overlap'],
                    mode=inf_cfg['mode'],
                    device=device
                )
            
            # --- FIX 1: Decollate Predictions ---
            # Use decollate_batch as the primary method, as outputs often contain metadata
            try:
                val_outputs_list = decollate_batch(val_outputs)
            except Exception:
                # Fallback for single batch output (B=1)
                val_outputs_list = [val_outputs.squeeze(0)]

            # --- FIX 2: Decollate Labels (CRITICAL) ---
            # For B=1, bypass decollate_batch entirely and manually squeeze 
            # the batch dimension to get a clean tensor list.
            val_labels_list = [val_labels.squeeze(0)]
            
            # 1. Post-process predictions (to discrete mask, using .cpu() for filtering)
            # detach() is necessary before moving to CPU to avoid tracking gradients
            val_outputs_pp = [post_pred(pred.detach().cpu()) for pred in val_outputs_list]
            
            # 2. Post-process labels (to one-hot format for metric, on CPU)
            # CRITICAL: We MUST use post_label here to get one-hot encoding for the DiceMetric.
            val_labels_pp = [post_label(label.detach().cpu()) for label in val_labels_list]
            
            # Compute metrics
            # Both y_pred and y are now processed and on CPU
            dice_metric(y_pred=val_outputs_pp, y=val_labels_pp)
            
            if (val_idx + 1) % 5 == 0:
                print(f"  Validated {val_idx + 1}/{len(val_loader)} batches")
    
    # Aggregate metric result
    metric_result = dice_metric.aggregate()
    if isinstance(metric_result, tuple):
        mean_dice, _ = metric_result
    else:
        mean_dice = metric_result
        
    mean_dice_scalar = mean_dice.item()
    dice_metric.reset()
    
    return mean_dice_scalar


# def train_fold(
#     fold_id: int,
#     train_files: List[Dict],
#     val_files: List[Dict],
#     config: dict
# ) -> Dict[str, float]:
#     """Train the model for a single fold."""
#     print(f"\n{'='*60}")
#     print(f"🚀 Starting Fold {fold_id}")
#     print(f"{'='*60}")
#     print(f"Train samples: {len(train_files)}, Val samples: {len(val_files)}")
    
#     # Setup paths and device
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # Initialize W&B
#     wandb_run = initialize_wandb(config, fold_id)
    
#     try:
#         # --- Data Loaders ---
#         train_transforms = get_train_transforms(config)
#         val_transforms = get_val_transforms(config)
        
#         train_ds = Dataset(data=train_files, transform=train_transforms)
#         val_ds = Dataset(data=val_files, transform=val_transforms)
        
#         sys_cfg = config['system']
#         train_cfg = config['training']
#         model_cfg = config['model']
        
#         train_loader = DataLoader(
#             train_ds, batch_size=train_cfg['batch_size'], shuffle=True,
#             num_workers=sys_cfg['num_workers'], collate_fn=list_data_collate, pin_memory=sys_cfg['pin_memory']
#         )
#         val_loader = DataLoader(
#             val_ds, batch_size=train_cfg['val_batch_size'], shuffle=False,
#             num_workers=sys_cfg['num_workers'], pin_memory=sys_cfg['pin_memory']
#         )
        
#         # --- Model Initialization ---
#         model = SwinUNETR(
#             img_size=tuple(model_cfg['roi_size']), 
#             in_channels=1,
#             out_channels=model_cfg['num_classes'],
#             feature_size=model_cfg['feature_size'],
#             use_checkpoint=model_cfg['use_checkpoint']
#         ).to(device)
        
#         _load_pretrained_weights(model, config, device) 
        
#         # --- Loss, Optimizer, Scheduler ---
#         loss_function = get_loss_function(config, device) # Pass device for class weights
#         optimizer, scheduler = setup_optimizer_and_scheduler(model, config)
        
#         # --- Metrics & Post-processing ---
#         dice_metric = DiceMetric(include_background=False, reduction="mean")
#         post_pred, post_label = get_post_processing_transforms(config) 
        
#         # Setup managers
#         checkpoint_mgr = CheckpointManager(config['checkpointing']['save_dir'], fold_id)
#         checkpoint_info = checkpoint_mgr.load_checkpoint(model, optimizer, device=device, strict=False)
        
#         start_epoch = checkpoint_info['epoch']
#         best_metric = checkpoint_info['best_metric']
#         best_metric_epoch = checkpoint_info['best_metric_epoch']
        
#         early_stopping = EarlyStopping(patience=config['training']['early_stopping']['patience'], mode="max")
#         early_stopping.counter = checkpoint_info['epochs_since_best']
#         early_stopping.best_score = best_metric if best_metric > -1 else None
        
#         scaler = torch.cuda.amp.GradScaler(enabled=config['system']['use_amp'])
        
#         # --- Training Loop ---
#         num_epochs = train_cfg['num_epochs']
#         val_interval = train_cfg['val_interval']
        
#         for epoch in range(start_epoch, num_epochs):
#             # Train
#             epoch_loss = train_one_epoch(model, train_loader, loss_function, optimizer, device, config, scaler, epoch)
#             log_metrics(wandb_run, {"train_loss": epoch_loss, "epoch": epoch + 1, "learning_rate": optimizer.param_groups[0]["lr"]})
            
#             # Validate
#             if (epoch + 1) % val_interval == 0:
#                 print("\nRunning validation...")
#                 mean_dice = validate(
#                     model, val_loader, dice_metric, device,
#                     config, post_pred, post_label, epoch # Pass post_label here
#                 )
                
#                 scheduler.step(mean_dice)
#                 print(f"Validation Dice: {mean_dice:.4f}")
                
#                 # Check if best model & save checkpoints
#                 is_best = mean_dice > best_metric
#                 if is_best:
#                     best_metric, best_metric_epoch, early_stopping.counter = mean_dice, epoch + 1, 0
#                     print(f"🎉 New best model! Dice: {best_metric:.4f}")
#                 else:
#                     early_stopping.counter += 1

#                 checkpoint_mgr.save_checkpoint(
#                     epoch=epoch, model=model, optimizer=optimizer,
#                     best_metric=best_metric, best_metric_epoch=best_metric_epoch,
#                     epochs_since_best=early_stopping.counter, is_best=is_best
#                 )
                
#                 log_metrics(wandb_run, {"val_mean_dice": mean_dice, "best_val_mean_dice": best_metric, "epochs_since_best": early_stopping.counter, "epoch": epoch + 1})
                
#                 if early_stopping(mean_dice):
#                     print(f"\n⏹️ Early stopping triggered at epoch {epoch + 1}")
#                     log_metrics(wandb_run, {"early_stopping_triggered": True, "early_stopping_epoch": epoch + 1})
#                     break
        
#         # Save final model
#         checkpoint_mgr.save_checkpoint(epoch=epoch, model=model, is_final=True)
        
#         print(f"Best Validation Dice: {best_metric:.4f} (epoch {best_metric_epoch})")
        
#         return {"fold": fold_id, "best_dice": best_metric, "best_epoch": best_metric_epoch}
    
#     except Exception as e:
#         print(f"\n❌ Error during training fold {fold_id}: {e}")
#         import traceback
#         traceback.print_exc()
#         raise
    
#     finally:
#         finalize_wandb(wandb_run, best_metric, best_metric_epoch)

def train_fold(
    fold_id: int,
    train_files: List[Dict],
    val_files: List[Dict],
    config: dict
) -> Dict[str, float]:
    """
    Train the model for a single fold, implementing W&B Sweep configuration override.
    """
    print(f"\n{'='*60}")
    print(f"Starting Fold {fold_id}")
    print(f"{'='*60}")
    print(f"Train samples: {len(train_files)}")
    print(f"Val samples: {len(val_files)}")
    
    # Setup paths and device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    output_dir = config['data']['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize W&B
    wandb_run = None
    try:
        wandb_run = initialize_wandb(config, fold_id)
    except Exception as e:
        print(f"Warning: Failed to initialize W&B: {e}")
        print("Continuing without W&B logging...")

    # --- SWEEP INTEGRATION: OVERWRITE CONFIGURATION ---
    # Merge W&B sweep parameters into the local config dictionary.
    if wandb_run:
        # Use wandb.run.config to get the dynamically generated parameters
        # Note: wandb.config is an object, converting it to dict for general usage
        sweep_config = dict(wandb_run.config) 
        
        # Update relevant configuration sections with values from the sweep trial
        if 'training' in sweep_config:
            config['training'].update(sweep_config['training'])
        if 'loss' in sweep_config:
            config['loss'].update(sweep_config['loss'])
        if 'augmentation' in sweep_config:
            config['augmentation'].update(sweep_config['augmentation'])
            
        print("✓ Configuration overwritten by W&B Sweep parameters.")
    # --- END SWEEP INTEGRATION ---
    
    try:
        # Create data loaders
        print("\nCreating data loaders...")
        train_transforms = get_train_transforms(config)
        val_transforms = get_val_transforms(config)
        
        train_ds = Dataset(data=train_files, transform=train_transforms)
        val_ds = Dataset(data=val_files, transform=val_transforms)
        
        sys_cfg = config['system']
        train_cfg = config['training']
        model_cfg = config['model']
        
        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg['batch_size'],
            shuffle=True,
            num_workers=sys_cfg['num_workers'],
            collate_fn=list_data_collate,
            pin_memory=sys_cfg['pin_memory']
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=train_cfg['val_batch_size'],
            shuffle=False,
            num_workers=sys_cfg['num_workers'],
            pin_memory=sys_cfg['pin_memory']
        )
        
        print(f"✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches: {len(val_loader)}")
        
        # Initialize model
        print("\nInitializing model...")
        model = SwinUNETR(
            img_size=tuple(model_cfg['roi_size']),
            in_channels=1,
            out_channels=model_cfg['num_classes'],
            feature_size=model_cfg['feature_size'],
            use_checkpoint=model_cfg['use_checkpoint']
        ).to(device)
        
        print(f"✓ Model created: {model.__class__.__name__}")
        
        # Load pretrained weights
        _load_pretrained_weights(model, config, device) 
        
        # Setup loss, optimizer, scheduler
        print("\nInitializing loss function...")
        # Note: get_loss_function must read the dynamically updated config (e.g., dice_weight)
        loss_function = get_loss_function(config, device)
        
        optimizer, scheduler = setup_optimizer_and_scheduler(model, config)
        
        # Setup metrics and post-processing
        dice_metric = DiceMetric(include_background=False, reduction="mean")
        post_pred, post_label = get_post_processing_transforms(config)
        
        # Setup checkpointing and early stopping managers
        output_dir = config['data']['output_dir'] # Ensure output_dir is defined
        checkpoint_mgr = CheckpointManager(output_dir, fold_id)
        
        # Resume state
        checkpoint_info = checkpoint_mgr.load_checkpoint(model, optimizer, device=device, strict=False)
        
        start_epoch = checkpoint_info['epoch']
        best_metric = checkpoint_info['best_metric']
        best_metric_epoch = checkpoint_info['best_metric_epoch']
        
        early_stopping = EarlyStopping(
            patience=config['training']['early_stopping']['patience'],
            mode="max"
        )
        early_stopping.counter = checkpoint_info['epochs_since_best']
        early_stopping.best_score = best_metric if best_metric > -1 else None
        
        # Setup AMP scaler
        scaler = torch.cuda.amp.GradScaler(enabled=config['system']['use_amp'])
        
        # Training loop
        print(f"\nStarting training from epoch {start_epoch + 1}")
        
        num_epochs = train_cfg['num_epochs']
        val_interval = train_cfg['val_interval']
        
        for epoch in range(start_epoch, num_epochs):
            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
            
            # Train
            epoch_loss = train_one_epoch(
                model, train_loader, loss_function, optimizer,
                device, config, scaler, epoch
            )
            
            print(f"Epoch {epoch + 1} - Avg Loss: {epoch_loss:.4f}")
            
            # Log training metrics
            log_metrics(wandb_run, {
                "train_loss": epoch_loss,
                "epoch": epoch + 1,
                "learning_rate": optimizer.param_groups[0]["lr"]
            })
            
            # Validate
            if (epoch + 1) % val_interval == 0:
                print("\nRunning validation...")
                mean_dice = validate(
                    model, val_loader, dice_metric, device,
                    config, post_pred, post_label, epoch
                )
                
                print(f"Validation Dice: {mean_dice:.4f}")
                
                # Update learning rate
                scheduler.step(mean_dice)
                
                # Check if best model
                is_best = mean_dice > best_metric
                if is_best:
                    best_metric = mean_dice
                    best_metric_epoch = epoch + 1
                    early_stopping.counter = 0
                    print(f"🎉 New best model! Dice: {best_metric:.4f}")
                else:
                    early_stopping.counter += 1
                    print(f"Epochs since best: {early_stopping.counter}")
                
                # Save checkpoint
                checkpoint_mgr.save_checkpoint(
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    best_metric=best_metric,
                    best_metric_epoch=best_metric_epoch,
                    epochs_since_best=early_stopping.counter,
                    is_best=is_best
                )
                
                # Log validation metrics
                log_metrics(wandb_run, {
                    "val_mean_dice": mean_dice,
                    "best_val_mean_dice": best_metric,
                    "epochs_since_best": early_stopping.counter,
                    "epoch": epoch + 1
                })
                
                # Check early stopping
                if early_stopping(mean_dice):
                    print(f"\n⏹️ Early stopping triggered at epoch {epoch + 1}")
                    print(f"Best Dice: {best_metric:.4f} (epoch {best_metric_epoch})")
                    log_metrics(wandb_run, {
                        "early_stopping_triggered": True,
                        "early_stopping_epoch": epoch + 1
                    })
                    break
            
        # Save final model
        checkpoint_mgr.save_checkpoint(
            epoch=epoch,
            model=model,
            is_final=True
        )
        
        print(f"\n{'='*60}")
        print(f"Fold {fold_id} Training Complete")
        print(f"{'='*60}")
        print(f"Best Validation Dice: {best_metric:.4f} (epoch {best_metric_epoch})")
        
        return {
            "fold": fold_id,
            "best_dice": best_metric,
            "best_epoch": best_metric_epoch,
            "final_epoch": epoch + 1
        }
    
    except Exception as e:
        print(f"\n❌ Error during training fold {fold_id}: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    finally:
        # Always finalize W&B
        if wandb_run is not None:
            finalize_wandb(wandb_run, best_metric, best_metric_epoch)



def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train SwinUNETR for medical image segmentation")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to configuration file")
    parser.add_argument("--fold", type=int, default=None, help="Train specific fold only (default: train all folds)")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    print("\n" + "="*60)
    print("Medical Image Segmentation Training")
    print("="*60)
    
    # Find and validate data
    train_val_data = find_data_pairs(config['data']['base_dir'], config['data']['mask_filename'])
    validate_data_integrity(train_val_data, config['model']['num_classes'])
    
    # Create cross-validation folds
    cv_config = config['cross_validation']
    folds_info = create_cross_validation_folds(
        train_val_data,
        num_folds=cv_config['n_splits'],
        random_state=cv_config['seed'],
        output_dir=config['data']['output_dir']
    )
    
    # Train folds
    results = []
    folds_to_train = [args.fold] if args.fold is not None else range(len(folds_info))
    
    for fold_id in folds_to_train:
        fold_info = folds_info[fold_id]
        train_files, val_files = get_fold_data(train_val_data, fold_info)
        
        try:
            fold_results = train_fold(fold_id, train_files, val_files, config)
            results.append(fold_results)
        except KeyboardInterrupt:
            print("\n\n⚠️ Training interrupted by user")
            break
        except Exception as e:
            print(f"\n❌ Failed to train fold {fold_id}: {e}")
            continue
    
    # Print summary
    if results:
        print("\n" + "="*60)
        print("Cross-Validation Summary")
        print("="*60)
        for result in results:
            print(f"Fold {result['fold']}: Best Dice = {result['best_dice']:.4f} (epoch {result['best_epoch']})")
        
        mean_dice = sum(r['best_dice'] for r in results) / len(results)
        print(f"\nMean Dice across folds: {mean_dice:.4f}")
        print("="*60)


if __name__ == "__main__":
    main()

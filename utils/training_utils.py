"""
Training utilities for medical image segmentation.
"""
import os
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
# FIX: The code must gracefully handle environments where wandb is not installed.
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False


class EarlyStopping:
    # ... (content remains the same, assuming it was correct)
    """Early stopping handler to stop training when validation metric stops improving."""
    
    def __init__(self, patience: int = 30, mode: str = "max", min_delta: float = 0.0):
        """
        Args:
            patience: Number of validations to wait before stopping
            mode: "max" for metrics to maximize (e.g., Dice), "min" for minimize (e.g., loss)
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            self.early_stop = True
            return True
            
        return False
        
    def reset(self):
        """Reset early stopping counter."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class CheckpointManager:
    """Manages model checkpoints during training."""
    # ... (content remains the same, assuming it was correct)
    def __init__(self, output_dir: str, fold_id: int):
        self.output_dir = output_dir
        self.fold_id = fold_id
        os.makedirs(output_dir, exist_ok=True)
        
        self.best_model_path = os.path.join(output_dir, f"best_model_fold_{fold_id}.pt")
        self.resume_checkpoint_path = os.path.join(output_dir, f"swin_checkpoint_fold_{fold_id}.pt")
        self.final_model_path = os.path.join(output_dir, f"final_model_fold_{fold_id}.pt")
    
    def save_checkpoint(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        best_metric: float,
        best_metric_epoch: int,
        epochs_since_best: int,
        is_best: bool = False,
        is_final: bool = False
    ):
        """
        Save model checkpoint.
        """
        checkpoint = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,
            "best_metric_epoch": best_metric_epoch,
            "epochs_since_best": epochs_since_best,
            "fold_id": self.fold_id,
        }
        
        # Always save resume checkpoint
        torch.save(checkpoint, self.resume_checkpoint_path)
        
        if is_best:
            torch.save(checkpoint, self.best_model_path)
            print(f"✅ Best model saved (metric={best_metric:.4f})")
        
        if is_final:
            torch.save(model.state_dict(), self.final_model_path)
            print(f"💾 Final model saved")
    
    def load_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        checkpoint_path: Optional[str] = None,
        device: torch.device = torch.device("cpu"),
        strict: bool = True
    ) -> Dict:
        """
        Load model checkpoint.
        """
        if checkpoint_path is None:
            checkpoint_path = self.resume_checkpoint_path
        
        if not os.path.exists(checkpoint_path):
            print(f"No checkpoint found at {checkpoint_path}")
            return {
                "epoch": 0,
                "best_metric": -1,
                "best_metric_epoch": -1,
                "epochs_since_best": 0
            }
        
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load model state
        try:
            model.load_state_dict(checkpoint["state_dict"], strict=strict)
            print("✓ Model weights loaded successfully")
        except Exception as e:
            print(f"Warning: Error loading model weights: {e}")
            if strict:
                raise
        
        # Load optimizer state
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print("✓ Optimizer state loaded successfully")
        except Exception as e:
            print(f"Warning: Error loading optimizer state: {e}")
        
        return {
            "epoch": checkpoint.get("epoch", 0) + 1,  # Start from next epoch
            "best_metric": checkpoint.get("best_metric", -1),
            "best_metric_epoch": checkpoint.get("best_metric_epoch", -1),
            "epochs_since_best": checkpoint.get("epochs_since_best", 0)
        }


def setup_optimizer_and_scheduler(
    model: nn.Module,
    config: dict
) -> tuple:
    """
    Setup optimizer and learning rate scheduler.
    """
    train_cfg = config['training']
    
    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg['learning_rate'],
        weight_decay=train_cfg['weight_decay']
    )
    
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",  # Maximize Dice score
        factor=train_cfg['scheduler']['factor'],
        patience=train_cfg['scheduler']['patience'],
        verbose=True,
        min_lr=train_cfg['scheduler']['min_lr']
    )
    
    return optimizer, scheduler


def initialize_wandb(config: dict, fold_id: int, resume: bool = True) -> Optional[wandb.run]:
    """
    Initialize Weights & Biases logging, with robust checks.
    """
    if not WANDB_AVAILABLE:
        print("W&B module not found. Logging disabled.")
        return None
        
    if not config['logging']['use_wandb']:
        print("W&B logging disabled by configuration.")
        return None
    
    wandb_config = {
        "fold": fold_id,
        **config['training'],
        **config['model'],
        "augmentation": config['augmentation'],
    }
    
    # We must ensure wandb.init is called inside a robust try/except block
    # in the main train_fold function, but here we prepare the parameters.
    
    run = wandb.init(
        project=config['logging']['wandb_project'],
        entity=config['logging'].get('entity'), # Use 'logging' key from config
        name=f"fold_{fold_id}",
        config=wandb_config,
        resume="allow" if resume else False
    )
    
    print(f"✓ W&B initialized: {run.url}")
    return run


def log_metrics(
    wandb_run: Optional[wandb.run],
    metrics: Dict[str, float],
    step: Optional[int] = None
):
    """
    Log metrics to Weights & Biases.
    """
    # FIX: Ensure we only attempt to log if wandb_run is an active run object
    if wandb_run is not None:
        if step is not None:
            metrics['step'] = step
        wandb.log(metrics)


def finalize_wandb(
    wandb_run: Optional[wandb.run],
    best_metric: float,
    best_metric_epoch: int
):
    """
    Finalize W&B run with summary metrics.
    """
    # FIX: Ensure we only attempt to finalize if wandb_run is an active run object
    if wandb_run is not None:
        wandb.run.summary["best_dice_fold"] = best_metric
        wandb.run.summary["best_dice_epoch_fold"] = best_metric_epoch
        wandb_run.finish()
        print("✓ W&B run finalized")

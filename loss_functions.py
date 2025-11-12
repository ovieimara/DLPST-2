"""
Loss functions for medical image segmentation.
Provides various loss options including combined losses.
"""
import torch
import torch.nn as nn
from typing import Optional, Dict # <--- FIX: Added Optional and Dict
from monai.losses import DiceLoss, FocalLoss, DiceCELoss, DiceFocalLoss, TverskyLoss


class CombinedLoss(nn.Module):
    """
    Combined loss function that allows mixing multiple losses.
    
    Common combinations:
    - Dice + Cross Entropy (good general purpose)
    """
    
    def __init__(
        self,
        loss_type: str = "dice_ce",
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        focal_weight: float = 0.0,
        tversky_weight: float = 0.0,
        to_onehot_y: bool = True,
        softmax: bool = True,
        include_background: bool = False,
        # Focal loss parameters
        focal_gamma: float = 2.0,
        # Tversky loss parameters
        tversky_alpha: float = 0.5,
        tversky_beta: float = 0.5,
        # --- CLASS WEIGHTS (CRUCIAL FIX) ---
        ce_class_weights: Optional[torch.Tensor] = None, # Tensor for class weighting
    ):
        """
        Initialize combined loss.
        """
        super().__init__()
        
        self.loss_type = loss_type
        
        # Auto-configure weights based on loss type
        if loss_type == "dice":
            self.dice_weight = 1.0
            self.ce_weight = 0.0
            self.focal_weight = 0.0
            self.tversky_weight = 0.0
        elif loss_type == "dice_ce":
            self.dice_weight = dice_weight
            self.ce_weight = ce_weight
            self.focal_weight = 0.0
            self.tversky_weight = 0.0
        elif loss_type == "dice_focal":
            self.dice_weight = dice_weight
            self.ce_weight = 0.0
            self.focal_weight = focal_weight
            self.tversky_weight = 0.0
        elif loss_type == "dice_tversky":
            self.dice_weight = dice_weight
            self.ce_weight = 0.0
            self.focal_weight = 0.0
            self.tversky_weight = tversky_weight
        elif loss_type == "custom":
            self.dice_weight = dice_weight
            self.ce_weight = ce_weight
            self.focal_weight = focal_weight
            self.tversky_weight = tversky_weight
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        
        # Initialize loss components
        self.dice_loss = DiceLoss(
            to_onehot_y=to_onehot_y,
            softmax=softmax,
            include_background=include_background
        )
        
        if self.ce_weight > 0:
            # FIX: Pass class weights to CrossEntropyLoss
            self.ce_loss = nn.CrossEntropyLoss(weight=ce_class_weights) 
        
        if self.focal_weight > 0:
            self.focal_loss = FocalLoss(
                to_onehot_y=to_onehot_y,
                gamma=focal_gamma,
                include_background=include_background
            )
        
        if self.tversky_weight > 0:
            self.tversky_loss = TverskyLoss(
                to_onehot_y=to_onehot_y,
                softmax=softmax,
                alpha=tversky_alpha,
                beta=tversky_beta,
                include_background=include_background
            )
        
        print(f"Using loss: {loss_type}")
        print(f"  Dice weight: {self.dice_weight}")
        print(f"  CE weight: {self.ce_weight}")
        print(f"  Focal weight: {self.focal_weight}")
        print(f"  Tversky weight: {self.tversky_weight}")
        
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        """
        total_loss = 0.0
        
        # Dice loss
        if self.dice_weight > 0:
            dice = self.dice_loss(input, target)
            total_loss += self.dice_weight * dice
        
        # Cross Entropy loss
        if self.ce_weight > 0:
            # CE expects (B, C, H, W, D) input and (B, H, W, D) target
            if target.shape[1] == 1:
                target_ce = target.squeeze(1).long()
            else:
                target_ce = torch.argmax(target, dim=1).long()
            ce = self.ce_loss(input, target_ce)
            total_loss += self.ce_weight * ce
        
        # Focal loss
        if self.focal_weight > 0:
            focal = self.focal_loss(input, target)
            total_loss += self.focal_weight * focal
        
        # Tversky loss
        if self.tversky_weight > 0:
            tversky = self.tversky_loss(input, target)
            total_loss += self.tversky_weight * tversky
        
        return total_loss


def get_loss_function(config: dict, device: torch.device) -> nn.Module:
    """
    Get loss function based on configuration, ensuring class weights are handled.
    """
    loss_config = config.get('loss', {})
    model_cfg = config.get('model', {})
    loss_type = loss_config.get('type', 'dice_ce')
    num_classes = model_cfg.get('num_classes', 2)
    
    # --- CRITICAL FIX: CLASS WEIGHTS FOR CROSS ENTROPY ---
    ce_class_weights = None
    if num_classes == 2:
        # Weights: [Background (0.1), Foreground (0.9)] - Tuned to prioritize CTVT
        ce_class_weights = torch.tensor([0.1, 0.9], device=device) 
    
    # --- MONAI Built-in Losses (for simplified usage) ---
    
    if loss_type == "dice_ce_builtin":
        return DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            include_background=loss_config.get('include_background', False),
            lambda_dice=loss_config.get('dice_weight', 0.5),
            lambda_ce=loss_config.get('ce_weight', 0.5),
            # Note: Cannot easily pass custom class_weights here!
        )
    
    elif loss_type == "dice_focal_builtin":
        return DiceFocalLoss(
            to_onehot_y=True,
            softmax=True,
            include_background=loss_config.get('include_background', False),
            gamma=loss_config.get('focal_gamma', 2.0),
            lambda_dice=loss_config.get('dice_weight', 0.5),
            lambda_focal=loss_config.get('focal_weight', 0.5),
        )
    
    # --- Custom CombinedLoss (Recommended for Weighted CE) ---
    
    else:
        return CombinedLoss(
            loss_type=loss_type,
            dice_weight=loss_config.get('dice_weight', 0.5),
            ce_weight=loss_config.get('ce_weight', 0.5),
            focal_weight=loss_config.get('focal_weight', 0.0),
            tversky_weight=loss_config.get('tversky_weight', 0.0),
            to_onehot_y=True,
            softmax=True,
            include_background=loss_config.get('include_background', False),
            focal_gamma=loss_config.get('focal_gamma', 2.0),
            tversky_alpha=loss_config.get('tversky_alpha', 0.5),
            tversky_beta=loss_config.get('tversky_beta', 0.5),
            
            # --- PASS THE WEIGHTS ---
            ce_class_weights=ce_class_weights 
        )


# Presets for common use cases
LOSS_PRESETS = {
    "balanced": {
        "type": "dice_ce",
        "dice_weight": 0.5,
        "ce_weight": 0.5,
        "description": "Balanced Dice + CE (good general purpose)"
    },
    "dice_focused": {
        "type": "dice_ce",
        "dice_weight": 0.7,
        "ce_weight": 0.3,
        "description": "More weight on Dice (good for overlap metrics)"
    },
    "ce_focused": {
        "type": "dice_ce",
        "dice_weight": 0.3,
        "ce_weight": 0.7,
        "description": "More weight on CE (good for sharp boundaries)"
    },
    "class_imbalance": {
        "type": "dice_focal",
        "dice_weight": 0.5,
        "focal_weight": 0.5,
        "focal_gamma": 2.0,
        "description": "Dice + Focal (good for class imbalance)"
    },
    "false_positive_control": {
        "type": "dice_tversky",
        "dice_weight": 0.5,
        "tversky_weight": 0.5,
        "tversky_alpha": 0.7,  # Higher = penalize FP more
        "tversky_beta": 0.3,
        "description": "Control false positives"
    },
    "false_negative_control": {
        "type": "dice_tversky",
        "dice_weight": 0.5,
        "tversky_weight": 0.5,
        "tversky_alpha": 0.3,
        "tversky_beta": 0.7,  # Higher = penalize FN more
        "description": "Control false negatives"
    },
}

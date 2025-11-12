# Medical Image Segmentation with SwinUNETR

A refactored and improved implementation of medical image segmentation using SwinUNETR with k-fold cross-validation.

## Features

- ✅ **Configuration-based**: All hyperparameters in YAML config file
- ✅ **Proper error handling**: Try-except blocks with cleanup
- ✅ **Modular design**: Separated utilities for data, transforms, and training
- ✅ **Data validation**: Checks file integrity before training
- ✅ **Robust checkpointing**: Automatic resume from interruptions
- ✅ **Early stopping**: Prevents overfitting
- ✅ **W&B integration**: Experiment tracking with proper cleanup
- ✅ **Gradient accumulation**: Train with effective larger batch sizes
- ✅ **AMP support**: Mixed precision training for memory efficiency
- ✅ **Post-processing**: Connected component analysis and hole filling
- ✅ **Comprehensive logging**: Clear progress indicators

## Project Structure

```
swin_unetr_refactored/
├── configs/
│   └── config.yaml          # Configuration file
├── utils/
│   ├── __init__.py
│   ├── data_utils.py        # Data loading and CV splits
│   ├── transforms.py        # MONAI transforms
│   └── training_utils.py    # Training utilities
├── train.py                 # Main training script
└── README.md               # This file
```

## Requirements

```bash
pip install torch torchvision
pip install monai
pip install scikit-learn
pip install pyyaml
pip install wandb  # Optional, for experiment tracking
```

## Configuration

Edit `configs/config.yaml` to customize:

### Data Settings
- `data.base_dir`: Training data directory
- `data.output_dir`: Where to save models and logs
- `data.intensity_window`: Intensity normalization range

### Model Settings
- `model.roi_size`: Patch size for training
- `model.spacing`: Target voxel spacing
- `model.num_classes`: Number of segmentation classes

### Training Settings
- `training.num_epochs`: Maximum epochs
- `training.batch_size`: Batch size per GPU
- `training.learning_rate`: Initial learning rate
- `training.accumulation_steps`: Gradient accumulation steps
- `training.early_stopping.patience`: Early stopping patience

### Augmentation Settings
- `augmentation.flip_prob`: Probability of random flipping
- `augmentation.rotation_prob`: Probability of rotation
- And more...

## Usage

### Train all folds
```bash
python train.py --config configs/config.yaml
```

### Train specific fold
```bash
python train.py --config configs/config.yaml --fold 0
```

### Resume training
Training automatically resumes from the last checkpoint if it exists.

## Key Improvements from Original Code

### 1. **Configuration Management**
- **Before**: Hardcoded constants scattered throughout code
- **After**: Centralized YAML configuration with documented parameters

### 2. **Error Handling**
- **Before**: No try-except blocks, crashes lose all progress
- **After**: Proper error handling with cleanup and graceful degradation

### 3. **Code Organization**
- **Before**: 620+ lines in single file with commented-out code
- **After**: Modular design with separate utility modules

### 4. **Data Validation**
- **Before**: Only warns about missing masks
- **After**: Validates file existence, integrity, and label ranges

### 5. **Checkpointing**
- **Before**: Hardcoded paths with fold number mismatch
- **After**: CheckpointManager class with automatic path generation

### 6. **Memory Management**
- **Before**: CPU↔GPU transfers in validation loop
- **After**: Keep tensors on device throughout

### 7. **Documentation**
- **Before**: Minimal comments, magic numbers
- **After**: Docstrings, type hints, explained parameters

### 8. **Reproducibility**
- **Before**: Fold information saved but not used consistently
- **After**: Stratified CV with protocol distribution tracking

### 9. **Training Loop**
- **Before**: Complex decollate_batch logic
- **After**: Simplified validation without unnecessary complexity

### 10. **Logging**
- **Before**: Basic print statements
- **After**: Structured logging with progress indicators

## Output Files

Training produces:
- `cv_folds.json`: Cross-validation split information
- `best_model_fold_X.pt`: Best model for each fold
- `final_model_fold_X.pt`: Final model after training
- `resume_checkpoint_fold_X.pt`: Checkpoint for resuming

## Advanced Usage

### Custom Configuration
Create a new config file:
```bash
cp configs/config.yaml configs/my_experiment.yaml
# Edit my_experiment.yaml
python train.py --config configs/my_experiment.yaml
```

### Disable W&B
Set in config:
```yaml
wandb:
  enabled: false
```

### Adjust for GPU Memory
If running out of memory:
```yaml
training:
  batch_size: 1  # Reduce if needed
  accumulation_steps: 8  # Increase to maintain effective batch size
  
model:
  roi_size: [48, 96, 96]  # Reduce patch size
  use_checkpoint: true  # Enable gradient checkpointing
```

## Troubleshooting

### Out of Memory
1. Reduce `batch_size`
2. Reduce `roi_size`
3. Enable `model.use_checkpoint`
4. Reduce `inference.sw_batch_size`

### Slow Training
1. Increase `system.num_workers`
2. Enable `system.pin_memory`
3. Use multiple GPUs (requires code modification)

### W&B Connection Issues
1. Check internet connection
2. Run `wandb login`
3. Or disable: `wandb.enabled: false`

## Test Set Evaluation

After training, evaluate your models on the test set using `evaluate.py`:

### Basic Usage

```bash
# Evaluate all folds on test set
python evaluate.py --config configs/config.yaml

# Evaluate specific fold
python evaluate.py --config configs/config.yaml --fold 0

# Save prediction NIfTI files
python evaluate.py --config configs/config.yaml --save-predictions

# Use ensemble of all folds
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

### What It Does

1. **Loads trained models** from each fold
2. **Runs inference** on test data using sliding window
3. **Computes metrics** (Dice score per sample)
4. **Saves results** as JSON and CSV
5. **Optionally saves** prediction NIfTI files

### Output Files

```
data/swin_unetr_finetune_output/test_results/
├── test_results.json           # Detailed per-sample results
├── test_summary.csv            # Summary statistics
├── predictions_fold_0/         # Predictions from fold 0 (if --save-predictions)
│   ├── patient001_pred.nii.gz
│   └── ...
├── predictions_fold_1/         # Predictions from fold 1
└── predictions_ensemble/       # Ensemble predictions (if --ensemble)
```

### Ensemble Evaluation

The ensemble mode averages predictions from all folds before post-processing:

```bash
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

This typically provides better performance than single models.

## Citation

If using SwinUNETR, please cite:
```
@article{tang2022self,
  title={Self-supervised pre-training of swin transformers for 3d medical image analysis},
  author={Tang, Yucheng and Yang, Dong and Li, Wenqi and Roth, Holger R and Landman, Bennett and Xu, Daguang and Nath, Vishwesh and Hatamizadeh, Ali},
  journal={CVPR},
  year={2022}
}
```

## License

[Your License Here]

## Contact

[Your Contact Information]

# Migration Guide: From Original to Refactored Code

## For Users of the Original Code

If you were using the original `train.py` script, here's how to migrate to the refactored version.

## Quick Migration (5 minutes)

### Step 1: Update Your Constants
Open `configs/config.yaml` and update these key values:

```yaml
data:
  base_dir: "YOUR_OLD_DATA_BASE_DIR"
  test_dir: "YOUR_OLD_TEST_BASE_DIR"
  output_dir: "YOUR_OLD_OUTPUT_DIR"

checkpointing:
  pretrained_path: "YOUR_OLD_PRETRAINED_CHECKPOINT_PATH"
```

### Step 2: Run
```bash
python train.py --config configs/config.yaml
```

That's it! The code will automatically resume from existing checkpoints if they exist.

## Mapping: Old Constants → New Config

| Old Variable | New Location | Notes |
|--------------|--------------|-------|
| `DATA_BASE_DIR` | `data.base_dir` | Same meaning |
| `TEST_BASE_DIR` | `data.test_dir` | Same meaning |
| `OUTPUT_DIR` | `data.output_dir` | Same meaning |
| `ROI_SIZE` | `model.roi_size` | Same meaning |
| `SPACING` | `model.spacing` | Same meaning |
| `BATCH_SIZE` | `training.batch_size` | Same meaning |
| `VAL_BATCH_SIZE` | `training.val_batch_size` | Same meaning |
| `NUM_EPOCHS` | `training.num_epochs` | Same meaning |
| `LEARNING_RATE` | `training.learning_rate` | Same meaning |
| `WEIGHT_DECAY` | `training.weight_decay` | Same meaning |
| `VAL_INTERVAL` | `training.val_interval` | Same meaning |
| `NUM_FOLDS` | `cross_validation.num_folds` | Same meaning |
| `RANDOM_STATE` | `cross_validation.random_state` | Same meaning |
| `num_classes` | `model.num_classes` | Capitalized in config |
| `EARLY_STOPPING_PATIENCE` | `training.early_stopping.patience` | Same meaning |
| `SCHEDULER_PATIENCE` | `training.scheduler.patience` | Same meaning |
| `SCHEDULER_FACTOR` | `training.scheduler.factor` | Same meaning |
| `PRETRAINED_CHECKPOINT_PATH` | `checkpointing.pretrained_path` | Same meaning |
| `WANDB_PROJECT_NAME` | `wandb.project_name` | Same meaning |

## Mapping: Old Hardcoded Values → New Config

| Old Hardcoded Value | New Location | Example |
|---------------------|--------------|---------|
| `a_min=92, a_max=3346` | `data.intensity_window` | Documented |
| `pos=4, neg=1, num_samples=5` | `augmentation.patch_sampling` | Documented |
| `prob=0.5` (flips) | `augmentation.flip_prob` | Configurable |
| `prob=0.3` (rotation) | `augmentation.rotation_prob` | Configurable |
| `range_x=0.05` | `augmentation.rotation_range` | Configurable |
| `prob=0.2` (zoom) | `augmentation.zoom_prob` | Configurable |
| `min_zoom=0.9, max_zoom=1.1` | `augmentation.zoom_range` | Configurable |
| `offsets=0.10` | `augmentation.shift_intensity_offset` | Configurable |
| `gamma=(0.7, 1.3)` | `augmentation.contrast_gamma_range` | Configurable |
| `std=0.01` | `augmentation.gaussian_noise_std` | Configurable |
| `min_size=20` | `postprocessing.min_object_size` | Configurable |
| `connectivity=1` | `postprocessing.connectivity` | Configurable |
| `sw_batch_size=4` | `inference.sw_batch_size` | Configurable |
| `overlap=0.5` | `inference.overlap` | Configurable |
| `num_workers=4` | `system.num_workers` | Configurable |
| `accum_steps = 4` | `training.accumulation_steps` | Configurable |
| `max_grad_norm = 1.0` | `training.max_grad_norm` | Configurable |

## What Changed Functionally?

### ✅ Same Behavior (No Changes Needed)
- Data loading logic
- Model architecture (SwinUNETR)
- Training loop mechanics
- Validation metrics
- Augmentation transforms
- Loss function (DiceLoss)
- Post-processing steps
- Checkpoint format

### ⚠️ Improved Behavior (Better, But Compatible)
- **Checkpointing**: Now works correctly for all folds (old bug fixed)
- **Error handling**: Won't crash and lose progress
- **Memory**: More efficient GPU memory usage
- **Logging**: More informative progress messages
- **Resume**: More robust checkpoint loading

### ❌ Incompatible Changes
**None!** Your old checkpoints will still work.

## If You Modified the Original Code

### Case 1: Changed Hyperparameters
**Solution**: Update `configs/config.yaml` instead of editing code

### Case 2: Changed Data Augmentation
**Solution**: Edit `utils/transforms.py` or add new augmentation to config

### Case 3: Changed Model Architecture
**Solution**: Edit `train.py` where model is created (line ~240)

### Case 4: Changed Loss Function
**Solution**: Edit `train.py` where loss is defined (line ~251)

### Case 5: Added Custom Metrics
**Solution**: Edit `validate()` function in `train.py`

### Case 6: Changed Data Structure
**Solution**: Edit `find_data_pairs()` in `utils/data_utils.py`

## Comparison: Running Both Versions

### Old Way
```bash
# Edit constants in train.py
vim train.py  # Change line 23-56

# Run
python train.py

# To change settings, edit code again
vim train.py
python train.py
```

### New Way
```bash
# Edit config file
vim configs/config.yaml

# Run
python train.py --config configs/config.yaml

# To try different settings
cp configs/config.yaml configs/experiment2.yaml
vim configs/experiment2.yaml
python train.py --config configs/experiment2.yaml
```

## Advantages of New Version

1. **No code editing needed** for experiments
2. **Multiple configs** for different experiments
3. **Better error messages** when something fails
4. **Automatic recovery** from crashes
5. **Cleaner code** easier to understand and modify
6. **Better documentation** with docstrings
7. **Type hints** for better IDE support
8. **Modular design** easier to test and extend

## Testing Migration

Run both versions with same settings to verify:

### Old Version
```bash
# Your old settings in old train.py
python old_train.py
# Note the Dice score
```

### New Version
```bash
# Same settings in config.yaml
python train.py --config configs/config.yaml
# Compare Dice score - should be very similar
```

Small differences (<0.01) are normal due to:
- Random seed timing
- Floating point precision
- PyTorch version differences

## Rollback Plan

If you need to revert to old code:
1. Old code still works unchanged
2. Checkpoints are compatible
3. Just use your old script

But the new version is recommended for:
- Better maintainability
- Proper error handling
- Easier experimentation
- Production readiness

## Getting Help

If migration issues arise:
1. Check `README.md` for detailed docs
2. Compare your old constants with `config.yaml`
3. Check `IMPROVEMENTS.md` to see what changed
4. Verify data paths are correct
5. Test with `--fold 0` first (single fold)

## Example: Full Migration

### Your Old train.py (lines 23-40)
```python
DATA_BASE_DIR = "data/mydata"
OUTPUT_DIR = "outputs/experiment1"
ROI_SIZE = [96, 96, 96]
BATCH_SIZE = 2
NUM_EPOCHS = 500
LEARNING_RATE = 1e-4
NUM_FOLDS = 5
PRETRAINED_CHECKPOINT_PATH = "models/pretrained.pt"
```

### New config.yaml
```yaml
data:
  base_dir: "data/mydata"
  output_dir: "outputs/experiment1"

model:
  roi_size: [96, 96, 96]

training:
  batch_size: 2
  num_epochs: 500
  learning_rate: 1.0e-4

cross_validation:
  num_folds: 5

checkpointing:
  pretrained_path: "models/pretrained.pt"
```

Then run:
```bash
python train.py --config configs/config.yaml
```

Done! 🎉

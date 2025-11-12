# Test Set Evaluation Guide

Complete guide for evaluating trained models on test data.

## Overview

The `evaluate.py` script provides comprehensive test set evaluation with:
- ✅ Single fold evaluation
- ✅ Multi-fold evaluation
- ✅ Ensemble prediction (averaging across folds)
- ✅ Per-sample metrics
- ✅ Aggregate statistics
- ✅ Prediction saving (optional)
- ✅ Results export (JSON + CSV)

## Quick Start

### Evaluate All Folds
```bash
python evaluate.py --config configs/config.yaml
```

### Evaluate With Ensemble
```bash
python evaluate.py --config configs/config.yaml --ensemble
```

### Save Predictions
```bash
python evaluate.py --config configs/config.yaml --save-predictions
```

### Complete Evaluation (Recommended)
```bash
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

## Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--config` | Path to config file | `configs/config.yaml` |
| `--fold` | Evaluate specific fold only | All folds |
| `--save-predictions` | Save prediction NIfTI files | False |
| `--ensemble` | Use ensemble of all folds | False |

## Usage Examples

### Example 1: Quick Evaluation (No Predictions Saved)
```bash
# Fastest option - just computes metrics
python evaluate.py --config configs/config.yaml
```

**Output:**
- `test_results/test_results.json` - Detailed results
- `test_results/test_summary.csv` - Summary table
- Console output with statistics

### Example 2: Single Fold Evaluation
```bash
# Evaluate only fold 0
python evaluate.py --config configs/config.yaml --fold 0
```

**Use when:**
- Testing quickly with one model
- Debugging
- Comparing specific folds

### Example 3: Save Predictions
```bash
# Evaluate all folds and save predictions
python evaluate.py --config configs/config.yaml --save-predictions
```

**Output:**
- Metrics (JSON/CSV)
- `predictions_fold_0/patient001_pred.nii.gz` (for each fold)
- `predictions_fold_1/patient001_pred.nii.gz`

**Use when:**
- Need to visualize predictions
- Want to manually inspect results
- Performing qualitative analysis

### Example 4: Ensemble Evaluation (Best Performance)
```bash
# Use ensemble for best results
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

**Output:**
- Individual fold metrics
- Ensemble metrics (usually best)
- `predictions_ensemble/patient001_pred.nii.gz`

**Use when:**
- Need best possible predictions
- Submitting to challenge/competition
- Final deployment

## Output Files

### Directory Structure
```
data/swin_unetr_finetune_output/test_results/
├── test_results.json              # Detailed per-sample results
├── test_summary.csv               # Summary table
├── predictions_fold_0/            # Predictions from fold 0
│   ├── patient001_pred.nii.gz
│   ├── patient002_pred.nii.gz
│   └── ...
├── predictions_fold_1/            # Predictions from fold 1
│   └── ...
└── predictions_ensemble/          # Ensemble predictions
    └── ...
```

### test_results.json
Complete results with per-sample metrics:

```json
[
  {
    "fold": 0,
    "num_samples": 20,
    "mean_dice": 0.8542,
    "std_dice": 0.0821,
    "median_dice": 0.8612,
    "min_dice": 0.6234,
    "max_dice": 0.9456,
    "per_sample": [
      {
        "patient_id": "patient001",
        "dice_score": 0.8912
      },
      ...
    ]
  },
  ...
]
```

### test_summary.csv
Easy-to-read summary:

```csv
Fold,N,Mean Dice,Std,Median,Min,Max
Fold 0,20,0.8542,0.0821,0.8612,0.6234,0.9456
Fold 1,20,0.8601,0.0765,0.8689,0.6543,0.9512
Ensemble (2 models),20,0.8723,0.0698,0.8756,0.6789,0.9587
```

## Understanding the Output

### Per-Fold Results
Each fold is evaluated independently:
- Shows variability across different training splits
- Identifies if certain folds perform better
- Useful for diagnosing training issues

### Cross-Fold Statistics
Aggregates across all folds:
- `Mean ± Std` - Average performance and consistency
- `Range` - Best and worst fold performance
- Indicates model stability

### Ensemble Results
Averages predictions from all folds:
- Usually provides best performance
- Reduces variance
- More robust predictions
- Recommended for final evaluation

## Metrics Explained

### Dice Score
- **Range**: 0.0 (no overlap) to 1.0 (perfect overlap)
- **Good performance**: > 0.80 for most medical tasks
- **Excellent performance**: > 0.90

**Per-sample metrics:**
- `mean_dice` - Average across all test samples
- `std_dice` - Standard deviation (lower = more consistent)
- `median_dice` - Middle value (robust to outliers)
- `min_dice` - Worst case performance
- `max_dice` - Best case performance

## Configuration Requirements

Ensure your `config.yaml` has test data configured:

```yaml
data:
  test_dir: "data/extendedPart_copy"  # Path to test data
  mask_filename: "mask_CTVT_427.nii.gz"
```

Test data should follow same structure as training data:
```
data/extendedPart_copy/
├── patient001/
│   └── MR_StorT2/
│       ├── image.nii.gz
│       └── mask_CTVT_427.nii.gz
└── patient002/
    └── ...
```

## Advanced Usage

### Custom Output Directory
Modify in `config.yaml`:
```yaml
data:
  output_dir: "path/to/custom/output"
```

Results will be saved to: `{output_dir}/test_results/`

### Memory Optimization
If running out of GPU memory during evaluation:

```yaml
inference:
  sw_batch_size: 2  # Reduce from 4
  
system:
  use_amp: true  # Enable mixed precision
```

### Batch Processing
The script processes one sample at a time for memory efficiency, but you can modify this in the code if you have sufficient GPU memory.

## Troubleshooting

### Issue: "Checkpoint not found"
**Cause:** Model checkpoint doesn't exist
**Solution:** 
- Check `data.output_dir` in config
- Ensure training completed successfully
- Verify fold number is correct

### Issue: "No images found in test directory"
**Cause:** Test data path is incorrect or empty
**Solution:**
- Check `data.test_dir` in config
- Verify directory structure matches expected format
- Run with `--config` flag pointing to correct config

### Issue: Out of GPU Memory
**Cause:** Test images too large or `sw_batch_size` too high
**Solution:**
```yaml
inference:
  sw_batch_size: 1  # Reduce to minimum
  
model:
  roi_size: [48, 96, 96]  # Reduce if needed
```

### Issue: Ensemble gives error
**Cause:** Not all fold models available
**Solution:**
- Train all folds first
- Or use `--fold X` to evaluate single fold

## Interpreting Results

### Good Results Indicators
- ✅ Mean Dice > 0.80
- ✅ Low std (< 0.10)
- ✅ Ensemble > individual folds
- ✅ Consistent across folds

### Potential Issues
- ⚠️ High variance between folds → Training instability
- ⚠️ Low minimum Dice → Failure cases need investigation
- ⚠️ Ensemble worse than best fold → Overfitting in some folds

### Example Analysis

```
Fold 0: Mean Dice = 0.85 ± 0.08
Fold 1: Mean Dice = 0.86 ± 0.07
Ensemble: Mean Dice = 0.87 ± 0.06
Cross-fold: 0.855 ± 0.005
```

**Interpretation:**
- ✅ Both folds perform well (>0.85)
- ✅ Consistent between folds (0.005 difference)
- ✅ Ensemble improves performance
- ✅ Low variance (0.06-0.08)
- **Conclusion:** Excellent, stable model

## Visualization

After saving predictions, visualize using:

### Python (with nibabel)
```python
import nibabel as nib
import matplotlib.pyplot as plt

# Load prediction
pred = nib.load('test_results/predictions_fold_0/patient001_pred.nii.gz')
pred_data = pred.get_fdata()

# Load original image
img = nib.load('data/extendedPart_copy/patient001/MR_StorT2/image.nii.gz')
img_data = img.get_fdata()

# Visualize middle slice
slice_idx = pred_data.shape[0] // 2
plt.subplot(1, 2, 1)
plt.imshow(img_data[slice_idx, :, :], cmap='gray')
plt.title('Image')
plt.subplot(1, 2, 2)
plt.imshow(pred_data[slice_idx, :, :], cmap='jet')
plt.title('Prediction')
plt.show()
```

### 3D Slicer
1. Open 3D Slicer
2. Load image.nii.gz as Volume
3. Load pred.nii.gz as Label Map
4. Adjust opacity for overlay

### ITK-SNAP
1. Open ITK-SNAP
2. Load image.nii.gz as Main Image
3. Load pred.nii.gz as Segmentation
4. Compare with ground truth

## Best Practices

1. **Always use ensemble for final evaluation** - Better performance
2. **Save predictions for important evaluations** - For visualization and debugging
3. **Check per-sample results** - Identify failure cases
4. **Compare with validation metrics** - Ensure no overfitting
5. **Visualize predictions** - Catch systematic errors

## Integration with Training

Complete workflow:

```bash
# 1. Train models
python train.py --config configs/config.yaml

# 2. Evaluate on test set
python evaluate.py --config configs/config.yaml --ensemble --save-predictions

# 3. Review results
cat data/swin_unetr_finetune_output/test_results/test_summary.csv

# 4. Visualize problematic cases (if any)
# Use 3D Slicer or custom scripts
```

## FAQs

**Q: Should I use ensemble or single fold?**
A: Ensemble almost always performs better. Use it for final evaluation.

**Q: How many test samples do I need?**
A: Depends on your task. Generally 20+ for reliable statistics.

**Q: Can I evaluate on validation set?**
A: Yes, just point `data.test_dir` to validation data path.

**Q: What if test set is too large?**
A: Process in batches or use lower `sw_batch_size`.

**Q: Can I change post-processing?**
A: Yes, edit `utils/transforms.py` → `get_post_processing_transforms()`

## Summary

The evaluation script provides:
- ✅ Comprehensive metrics
- ✅ Multiple evaluation modes
- ✅ Optional prediction saving
- ✅ Easy result interpretation
- ✅ Production-ready output

Recommended command for final evaluation:
```bash
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

This gives you the best predictions, complete metrics, and saved outputs for further analysis.

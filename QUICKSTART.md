# Quick Start Guide

## Installation

1. **Clone/Download the code**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Login to W&B (optional)**:
   ```bash
   wandb login
   ```

## Configuration

Edit `configs/config.yaml` for your dataset:

```yaml
data:
  base_dir: "path/to/your/data"  # Update this
  output_dir: "path/to/outputs"  # Update this
```

## Run Training

### Quick test (single fold)
```bash
python train.py --config configs/config.yaml --fold 0
```

### Full cross-validation
```bash
python train.py --config configs/config.yaml
```

## Monitor Training

1. **Console output**: Progress bars and metrics
2. **W&B dashboard**: Visit the URL printed at start
3. **Output directory**: Check for saved models

## Common Issues

### Out of Memory
```yaml
training:
  batch_size: 1
  accumulation_steps: 8

model:
  roi_size: [48, 96, 96]  # Smaller patches
```

### Slow Loading
```yaml
system:
  num_workers: 8  # Increase based on CPU cores
```

### W&B Disabled
```yaml
wandb:
  enabled: false
```

## File Structure

```
your_project/
├── data/
│   └── basePart/          # Your training data
│       ├── patient001/
│       │   └── MR_StorT2/
│       │       ├── image.nii.gz
│       │       └── mask_CTVT_427.nii.gz
│       └── patient002/
│           └── ...
└── swin_unetr_refactored/ # This code
    ├── configs/
    ├── utils/
    └── train.py
```

## Output Files

After training:
```
data/swin_unetr_finetune_output/
├── cv_folds.json                    # CV split info
├── best_model_fold_0.pt             # Best model for fold 0
├── final_model_fold_0.pt            # Final model for fold 0
├── resume_checkpoint_fold_0.pt      # Resume checkpoint
└── best_model_fold_1.pt             # Best model for fold 1
```

## Resume Training

Training automatically resumes from last checkpoint. Just run:
```bash
python train.py --config configs/config.yaml
```

## Next Steps

1. ✅ Train all folds
2. ✅ Evaluate on test set
   ```bash
   python evaluate.py --config configs/config.yaml --ensemble --save-predictions
   ```
3. ⏳ Visualize predictions
4. ⏳ Deploy best model

## Get Help

- Check `README.md` for detailed documentation
- Check `IMPROVEMENTS.md` to see what was fixed
- Review config comments in `configs/config.yaml`

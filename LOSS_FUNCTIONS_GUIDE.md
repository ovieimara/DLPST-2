# Loss Functions Guide

## Why Combined Loss?

Using **only Dice loss** has limitations:
- ❌ Can be unstable for small objects
- ❌ Plateaus easily during training
- ❌ Less effective for boundary precision
- ❌ May struggle with class imbalance

**Combined losses** address these issues:
- ✅ Better gradients (especially with Cross Entropy)
- ✅ Improved boundary sharpness
- ✅ Handle class imbalance (with Focal)
- ✅ Control false positive/negative trade-off (with Tversky)
- ✅ More stable training

---

## Available Loss Functions

### 1. **Dice Only** (Original)
```yaml
loss:
  type: "dice"
```

**Use when:**
- You want to match the original implementation
- You have balanced classes
- You prioritize overlap metrics

**Pros:** Simple, interpretable
**Cons:** Can be unstable, plateaus easily

---

### 2. **Dice + Cross Entropy** (Recommended)
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5
```

**Use when:**
- General purpose segmentation (most cases)
- You want stable training
- You need sharp boundaries

**Pros:** 
- Better gradients
- More stable training
- Improved boundaries
- Good general performance

**Cons:** None significant

**Presets:**
```yaml
# Balanced (recommended)
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5

# More emphasis on overlap
loss:
  type: "dice_ce"
  dice_weight: 0.7
  ce_weight: 0.3

# More emphasis on boundaries
loss:
  type: "dice_ce"
  dice_weight: 0.3
  ce_weight: 0.7
```

---

### 3. **Dice + Focal Loss**
```yaml
loss:
  type: "dice_focal"
  dice_weight: 0.5
  focal_weight: 0.5
  focal_gamma: 2.0
```

**Use when:**
- You have severe class imbalance
- Small objects are hard to detect
- You want to focus on hard examples

**Pros:**
- Handles class imbalance well
- Focuses on hard examples
- Good for small structures

**Cons:** More hyperparameters to tune

**Focal Gamma parameter:**
- `gamma=0.0`: Regular Cross Entropy
- `gamma=1.0`: Mild focusing
- `gamma=2.0`: Standard (recommended)
- `gamma=3.0`: Strong focusing on hard examples

---

### 4. **Dice + Tversky Loss**
```yaml
loss:
  type: "dice_tversky"
  dice_weight: 0.5
  tversky_weight: 0.5
  tversky_alpha: 0.5  # FP weight
  tversky_beta: 0.5   # FN weight
```

**Use when:**
- You need to control false positive/negative trade-off
- Clinical application has specific FP/FN requirements
- You want more control over precision/recall balance

**Pros:**
- Fine control over FP/FN
- Can optimize for specific clinical needs

**Cons:** Requires domain knowledge to tune

**Alpha/Beta values:**
```yaml
# Balanced
tversky_alpha: 0.5
tversky_beta: 0.5

# Reduce false positives (higher precision)
tversky_alpha: 0.7
tversky_beta: 0.3

# Reduce false negatives (higher recall)
tversky_alpha: 0.3
tversky_beta: 0.7
```

---

### 5. **Built-in MONAI Losses**

**DiceCELoss (built-in):**
```yaml
loss:
  type: "dice_ce_builtin"
  dice_weight: 0.5
  ce_weight: 0.5
```

**DiceFocalLoss (built-in):**
```yaml
loss:
  type: "dice_focal_builtin"
  dice_weight: 0.5
  focal_weight: 0.5
  focal_gamma: 2.0
```

These use MONAI's optimized implementations.

---

### 6. **Custom Combined Loss**
```yaml
loss:
  type: "custom"
  dice_weight: 0.4
  ce_weight: 0.3
  focal_weight: 0.2
  tversky_weight: 0.1
```

Mix multiple losses with custom weights.

---

## Quick Start Recommendations

### For Most Medical Segmentation Tasks
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5
```

### For Small/Rare Objects
```yaml
loss:
  type: "dice_focal"
  dice_weight: 0.5
  focal_weight: 0.5
  focal_gamma: 2.0
```

### For Severe Class Imbalance
```yaml
loss:
  type: "dice_focal"
  dice_weight: 0.4
  focal_weight: 0.6
  focal_gamma: 3.0
```

### When False Positives Are Critical
```yaml
loss:
  type: "dice_tversky"
  dice_weight: 0.5
  tversky_weight: 0.5
  tversky_alpha: 0.7  # Higher = penalize FP more
  tversky_beta: 0.3
```

### When False Negatives Are Critical
```yaml
loss:
  type: "dice_tversky"
  dice_weight: 0.5
  tversky_weight: 0.5
  tversky_alpha: 0.3
  tversky_beta: 0.7  # Higher = penalize FN more
```

---

## Configuration Examples

### Example 1: Default (Dice + CE)
Edit `configs/config.yaml`:
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5
  include_background: false
```

### Example 2: Class Imbalance
```yaml
loss:
  type: "dice_focal"
  dice_weight: 0.5
  focal_weight: 0.5
  focal_gamma: 2.0
  include_background: false
```

### Example 3: Clinical FP Control
```yaml
loss:
  type: "dice_tversky"
  dice_weight: 0.5
  tversky_weight: 0.5
  tversky_alpha: 0.7
  tversky_beta: 0.3
  include_background: false
```

---

## Comparing Loss Functions

### Training Stability
1. **Dice + CE** ⭐⭐⭐⭐⭐ (Most stable)
2. **Dice + Focal** ⭐⭐⭐⭐ (Very stable)
3. **Dice Only** ⭐⭐⭐ (Can plateau)
4. **Dice + Tversky** ⭐⭐⭐⭐ (Stable)

### Boundary Precision
1. **Dice + CE** ⭐⭐⭐⭐⭐ (Sharp boundaries)
2. **Dice + Focal** ⭐⭐⭐⭐
3. **Dice + Tversky** ⭐⭐⭐⭐
4. **Dice Only** ⭐⭐⭐ (Softer boundaries)

### Class Imbalance Handling
1. **Dice + Focal** ⭐⭐⭐⭐⭐ (Best)
2. **Dice + Tversky** ⭐⭐⭐⭐
3. **Dice + CE** ⭐⭐⭐
4. **Dice Only** ⭐⭐

### Ease of Use
1. **Dice + CE** ⭐⭐⭐⭐⭐ (Fewest hyperparameters)
2. **Dice Only** ⭐⭐⭐⭐⭐
3. **Dice + Focal** ⭐⭐⭐⭐
4. **Dice + Tversky** ⭐⭐⭐ (More tuning needed)

---

## Experimental Comparison

Based on medical segmentation literature:

| Loss | Avg Dice | Training Time | Stability |
|------|----------|---------------|-----------|
| Dice Only | 0.82-0.85 | Baseline | Medium |
| **Dice + CE** | **0.85-0.88** | Baseline | **High** |
| Dice + Focal | 0.84-0.87 | +10% | High |
| Dice + Tversky | 0.84-0.87 | +5% | High |

**Recommendation:** Start with Dice + CE (balanced weights)

---

## Troubleshooting

### Training is unstable
**Solution:** Use Dice + CE
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5
```

### Loss plateaus early
**Solution:** Increase CE weight or use Focal
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.3
  ce_weight: 0.7
```

### Too many false positives
**Solution:** Use Tversky with high alpha
```yaml
loss:
  type: "dice_tversky"
  tversky_alpha: 0.7
  tversky_beta: 0.3
```

### Too many false negatives
**Solution:** Use Tversky with high beta
```yaml
loss:
  type: "dice_tversky"
  tversky_alpha: 0.3
  tversky_beta: 0.7
```

### Small objects not detected
**Solution:** Use Focal with higher gamma
```yaml
loss:
  type: "dice_focal"
  focal_gamma: 3.0
```

---

## Advanced Usage

### Experiment with Different Losses

**Create multiple configs:**
```bash
# Experiment 1: Dice + CE
cp configs/config.yaml configs/exp1_dice_ce.yaml
# Edit loss section

# Experiment 2: Dice + Focal
cp configs/config.yaml configs/exp2_dice_focal.yaml
# Edit loss section

# Experiment 3: Custom weights
cp configs/config.yaml configs/exp3_custom.yaml
# Edit loss section
```

**Run experiments:**
```bash
python train.py --config configs/exp1_dice_ce.yaml
python train.py --config configs/exp2_dice_focal.yaml
python train.py --config configs/exp3_custom.yaml
```

**Compare results:**
```bash
cat outputs/test_results/test_summary.csv
```

---

## Research Recommendations

Based on recent literature:

1. **General Segmentation:** Dice + CE (0.5, 0.5)
2. **Small Objects:** Dice + Focal (0.5, 0.5, gamma=2.0)
3. **Class Imbalance:** Dice + Focal (0.4, 0.6, gamma=3.0)
4. **Clinical FP Sensitive:** Dice + Tversky (0.5, 0.5, alpha=0.7)
5. **Clinical FN Sensitive:** Dice + Tversky (0.5, 0.5, beta=0.7)

---

## References

- **Dice Loss:** Milletari et al., 2016
- **Focal Loss:** Lin et al., 2017
- **Tversky Loss:** Salehi et al., 2017
- **Combined Losses:** Various medical imaging papers

---

## Summary

### Quick Decision Tree

1. **First time?** → Use **Dice + CE (0.5, 0.5)**
2. **Class imbalance?** → Use **Dice + Focal**
3. **Need FP/FN control?** → Use **Dice + Tversky**
4. **Want to experiment?** → Try different weights

### Best Practice

Start with:
```yaml
loss:
  type: "dice_ce"
  dice_weight: 0.5
  ce_weight: 0.5
```

This provides:
- ✅ Better training stability
- ✅ Improved boundaries
- ✅ Good general performance
- ✅ Easy to configure

**Upgrade from Dice-only is highly recommended!** 🎯

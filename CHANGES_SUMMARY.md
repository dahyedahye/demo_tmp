# Hybrid Model Training Fixes

## Changes Made to `networks/hybrid_trainer.py`

### 1. Fixed F3Net Input Size (Line 124)
**BEFORE:**
```python
img_size = 299  # F3Net uses 299x299 images
```

**AFTER:**
```python
# Use 256x256 to match F3Net pretrained checkpoint (f3net_best.pth)
# This allows proper loading of pretrained weights before training
img_size = 256
```

**Why:** The F3Net pretrained checkpoint (`F3Net/f3net_best.pth`) contains weights trained on 256×256 images, not 299×299. This caused size mismatch errors when trying to load the pretrained weights.

---

### 2. Made F3Net Components Trainable (Lines 70-96)

**BEFORE (with fix_backbone=True):**
- ✅ Trainable: Only projection layers + hybrid attention
- ❌ Frozen: CLIP backbone + ALL F3Net components

**AFTER (with fix_backbone=True):**
- ✅ **Trainable**: 
  - FAD_head (frequency filters)
  - FAD_xcep (Xception backbone)
  - FAD_channel_reduce + FAD_bn_reduce
  - LFS_head (frequency filters)
  - LFS_xcep (Xception backbone)
  - LFS_channel_reduce + LFS_bn_reduce
  - fad_projection + lfs_projection
  - hybrid_attention
- ❌ **Frozen**: CLIP backbone only

**Why:** F3Net needs to be trainable to learn deepfake-specific frequency patterns. Only CLIP should be frozen since it's a powerful pretrained vision model.

---

## Training Configuration Summary

### With `--fix_backbone` (Recommended):
```
FROZEN: CLIP (ViT-L/14)
TRAINABLE: All F3Net + Projections + Hybrid Attention
```

### Without `--fix_backbone`:
```
FROZEN: Nothing
TRAINABLE: Everything (CLIP + F3Net + Projections + Hybrid Attention)
```

---

## Expected Behavior After Fix

### During Training Initialization:
1. ✅ F3Net initialized with 256×256
2. ✅ `F3Net/f3net_best.pth` loads successfully (no size mismatch)
3. ✅ F3Net components are trainable
4. ✅ CLIP backbone is frozen
5. ✅ Training proceeds with proper gradients

### During Evaluation:
1. ✅ No size mismatch warnings
2. ✅ Model loads correctly from checkpoint
3. ✅ All components have correct weights

---

## Number of Trainable Parameters

### Before Fix (fix_backbone=True):
- ~10M parameters (only projections + attention)

### After Fix (fix_backbone=True):
- ~40M parameters (entire F3Net + projections + attention)
- CLIP frozen: ~300M parameters (not trained)

This is the correct setup for leveraging pretrained F3Net while fine-tuning it for your specific deepfake detection task!


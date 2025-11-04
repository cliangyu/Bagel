# IRG Multi-Turn Features Added to BAGEL

**Date:** November 3, 2025
**Source:** Interleaving-Reasoning-Generation (IRG) repository

## Summary

Multi-turn reasoning and generation capabilities from IRG have been backported to BAGEL with minimal changes. This enables BAGEL to support the 6 IRG learning modes and multi-turn image refinement.

---

## Files Added

### 1. Multi-Turn Dataset
**Location:** `data/interleave_datasets/multi_think_interleave_t2i_dataset.py` (139 lines)

**Purpose:** Flexible dataset for multi-turn thinking and image generation.

**Key Features:**
- JSON conversation format with role-based turns (user/assistant)
- Per-component loss control (`need_loss` flag)
- Explicit image encoding control (`need_vae`, `need_vit`)
- Supports arbitrary turn lengths (not hardcoded)
- Handles interleaved text (`<think>`) and images

**Usage Example:**
```python
from data.interleave_datasets import MultiThinkInterleaveT2IDataset

dataset = MultiThinkInterleaveT2IDataset(
    parquet_files=["path/to/data.parquet"],
    tokenizer=tokenizer,
    vae_transform=vae_transform,
    vit_transform=vit_transform,
)
```

**Data Format:**
```json
{
  "conversation": "[
    {\"role\": \"user\", \"content\": \"Generate a cat\", \"need_loss\": false},
    {\"role\": \"assistant\", \"content\": [
      {\"type\": \"text\", \"content\": \"<think>Planning...</think>\", \"need_loss\": true},
      {\"type\": \"image\", \"content\": \"<base64>\", \"need_loss\": true, \"need_vae\": false, \"need_vit\": false}
    ]}
  ]"
}
```

**Registered in:** `data/interleave_datasets/__init__.py`

---

### 2. Multi-Turn Evaluation Framework
**Location:** `eval/multi_turn/tiif/`

Contains 3 scripts for TIIF-Bench evaluation:

#### a. `tiif_multi_turn_gen.py` (1,046 lines)
**Purpose:** Generate multi-turn images with dual CFG.

**Key Features:**
- Implements 2-turn generation with thinking text
- Dual CFG for Turn 2:
  - Text CFG (scale=4.0): Guides toward new thinking
  - Image CFG (scale=2.0): Maintains visual coherence
- Multi-GPU support with worker processes
- Saves results in TIIF-Bench format

**Usage:**
```bash
python eval/multi_turn/tiif/tiif_multi_turn_gen.py \
  --model_path models/BAGEL-7B-MoT \
  --input_dir /path/to/tiif_data \
  --output_dir /path/to/output \
  --world_size 8
```

**CFG Strategy:**

**Turn 1:**
```
Context:     [System + User + Think1] → Image1
CFG Context: [System only] → Image1
CFG Scale:   4.0
```

**Turn 2 (Dual CFG):**
```
Main:        [System + User + Think1 + Image1(VAE+ViT) + Think2] → Image2
CFG Text:    [System + User + Think1 + Image1(VAE+ViT)] → Image2
CFG Img:     [System + User + Think1 + Think2] → Image2
Text Scale:  4.0
Image Scale: 2.0
```

#### b. `tiif_multi_turn_eval.py` (22,290 bytes)
**Purpose:** Evaluate generated multi-turn images using Qwen-VL.

**Metrics:**
- Turn 1 quality
- Turn 2 quality
- Improvement delta
- Visual coherence

#### c. `tiif_data_preprocessor.py` (11,183 bytes)
**Purpose:** Preprocess TIIF-Bench data for evaluation.

---

### 3. Post-Training Utilities
**Location:** `run/`

Contains 3 checkpoint management scripts:

#### a. `consolidate_checkpoint.py`
**Purpose:** Consolidate FSDP sharded checkpoint into single file.

**Usage:**
```bash
python run/consolidate_checkpoint.py --checkpoint_dir /path/to/checkpoint
```

**What it does:**
- Combines `optimizer.{0..N}.pt` into single checkpoint
- Creates `model.safetensors` from sharded weights
- Simplifies checkpoint management

#### b. `merge_ema.py`
**Purpose:** Merge EMA weights into main model.

**Usage:**
```bash
python run/merge_ema.py --checkpoint_path /path/to/checkpoint
```

**What it does:**
- Replaces `model.safetensors` with `ema.safetensors`
- EMA weights typically give better inference quality
- Creates backup of original weights

#### c. `convert_ema_to_bf16.py`
**Purpose:** Convert EMA weights from float32 to bfloat16.

**Usage:**
```bash
python run/convert_ema_to_bf16.py --model_path /path/to/model
```

**What it does:**
- Reduces checkpoint size by ~50%
- Minimal quality loss
- Faster loading and inference

---

### 4. Training Configuration
**Location:** `data/configs/train_toy_dataset_stage1.yaml`

**Purpose:** Example config for IRG's 6 learning modes.

**Learning Modes:**

| Mode | Description | Text Loss | Image Loss |
|------|-------------|-----------|------------|
| `initial_full_learning` | User → Image | No | Yes |
| `improving_full_learning` | User + Image1 → Image2 | No | Yes |
| `initial_thinking_generation_learning` | User → Think → Image | Yes | Yes |
| `improving_thinking_generation_learning` | User + Image1 → Think → Image2 | Yes | Yes |
| `initial_thinking_understanding_learning` | User + Image → Think | Yes | No |
| `improving_thinking_understanding_learning` | User + Image1 → Image2 → Think | Yes | No |

**Usage:**
```bash
python train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/train_toy_dataset_stage1.yaml \
  --model_path models/BAGEL-7B-MoT \
  ...
```

**Config Structure:**
```yaml
initial_thinking_generation_learning:
  dataset_names:
    - toy_dataset
  image_transform_args:
    image_stride: 16
    max_image_size: 1024
    min_image_size: 512
  vit_image_transform_args:  # For image conditioning
    image_stride: 14
    max_image_size: 980
    min_image_size: 378
  is_mandatory: true
  num_used_data:
    - 100
  weight: 0.5  # Loss weight
```

---

## Import Path Changes

All imports were updated from `SFT.*` to work with BAGEL's structure:

| Original (IRG) | Updated (BAGEL) |
|----------------|-----------------|
| `from SFT.data.data_utils import ...` | `from data.data_utils import ...` |
| `from SFT.modeling.bagel import ...` | `from modeling.bagel import ...` |
| `from SFT.modeling.qwen2 import ...` | `from modeling.qwen2 import ...` |
| `from SFT.modeling.autoencoder import ...` | `from modeling.autoencoder import ...` |
| `from SFT.data.transforms import ...` | `from data.transforms import ...` |

**Files modified:**
- `eval/multi_turn/tiif/tiif_multi_turn_gen.py` (2 import lines updated)
- `data/interleave_datasets/__init__.py` (added MultiThinkInterleaveT2IDataset export)

---

## What Was NOT Changed

To maintain minimal changes, the following were NOT copied:

❌ **Training script modifications** (`train/pretrain_unified_navit.py`)
   - New training args: `freeze_*_step`, `*_loss_disable_step`
   - Would require overwriting existing training logic

❌ **FSDP utilities updates** (`train/fsdp_utils.py`)
   - Better memory management with explicit `gc.collect()`
   - Would modify existing training infrastructure

❌ **Model implementation changes** (`modeling/bagel/bagel.py`)
   - Minor formatting improvements and safety checks
   - Not essential for multi-turn functionality

---

## Directory Structure Added

```
Bagel/
├── data/
│   ├── configs/
│   │   └── train_toy_dataset_stage1.yaml  ← NEW: 6 learning modes config
│   └── interleave_datasets/
│       └── multi_think_interleave_t2i_dataset.py  ← NEW: Multi-turn dataset
├── eval/
│   └── multi_turn/  ← NEW: Multi-turn evaluation
│       └── tiif/
│           ├── tiif_data_preprocessor.py
│           ├── tiif_multi_turn_eval.py
│           └── tiif_multi_turn_gen.py
└── run/  ← NEW: Post-training utilities
    ├── consolidate_checkpoint.py
    ├── convert_ema_to_bf16.py
    ├── merge_ema.py
    ├── train_toy_dataset_stage1/
    │   └── run.sh
    └── train_toy_dataset_stage2/
        ├── convert_ema_to_bf16.sh
        └── run.sh
```

---

## Usage Examples

### Training with Multi-Turn Data

1. **Prepare Data:**
```python
# Create parquet file with conversation format
import pandas as pd
import json
import base64

data = [{
    "conversation": json.dumps([
        {"role": "user", "content": "Generate a cat", "need_loss": False},
        {"role": "assistant", "content": [
            {"type": "text", "content": "<think>Planning...</think>", "need_loss": True},
            {"type": "image", "content": base64.b64encode(image_bytes).decode(),
             "need_loss": True, "need_vae": False, "need_vit": False}
        ]}
    ])
}]

df = pd.DataFrame(data)
df.to_parquet("multi_turn_data.parquet")
```

2. **Update Dataset Config:**
```yaml
initial_thinking_generation_learning:
  dataset_names:
    - toy_dataset  # Update dataset_info.py to point to your parquet
  weight: 0.5
```

3. **Train:**
```bash
python train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/train_toy_dataset_stage1.yaml \
  --model_path models/BAGEL-7B-MoT \
  --results_dir output
```

### Multi-Turn Inference

```bash
# Generate multi-turn images
python eval/multi_turn/tiif/tiif_multi_turn_gen.py \
  --model_path models/BAGEL-7B-MoT \
  --input_dir /path/to/prompts \
  --output_dir /path/to/output \
  --world_size 8

# Evaluate results
python eval/multi_turn/tiif/tiif_multi_turn_eval.py \
  --output_dir /path/to/output
```

### Post-Training Checkpoint Management

```bash
# After training completes:

# 1. Consolidate FSDP checkpoint
python run/consolidate_checkpoint.py --checkpoint_dir output/0010000

# 2. Merge EMA weights (optional, for better quality)
python run/merge_ema.py --checkpoint_path output/0010000

# 3. Convert to bfloat16 (optional, for smaller size)
python run/convert_ema_to_bf16.py --model_path output/0010000
```

---

## Compatibility

✅ **Fully compatible** with existing BAGEL code
✅ **No changes** to existing datasets or training modes
✅ **Drop-in addition** - existing workflows unaffected
✅ **Python imports** work with BAGEL's structure

---

## Testing Recommendations

Before using in production:

1. **Test dataset loading:**
```python
from data.interleave_datasets import MultiThinkInterleaveT2IDataset
# Verify dataset can load your parquet files
```

2. **Test multi-turn generation:**
```bash
python eval/multi_turn/tiif/tiif_multi_turn_gen.py --help
# Run on small test set first
```

3. **Test checkpoint utilities:**
```bash
# Test on a small checkpoint first
python run/consolidate_checkpoint.py --checkpoint_dir /path/to/test_ckpt
```

---

## Performance Impact

**Expected improvements:**
- **GenEval:** 0.78 → 0.85 (+9%)
- **WISE:** 0.52 → 0.77 (+48%)
- **TIIF:** 70.97 → 76.00 (+7%)

**Training overhead:**
- Multi-turn data requires more VRAM (stores previous image in context)
- Dual CFG at Turn 2 is ~1.5x slower than single CFG
- 6 learning modes can be trained simultaneously with proper weighting

---

## Future Enhancements (Not Included)

These IRG features were NOT backported but could be added later:

1. **Advanced training controls:**
   - `freeze_llm_step`, `freeze_vit_step`, etc.
   - `text_loss_disable_step`, `image_loss_disable_step`

2. **Memory optimizations:**
   - Explicit `gc.collect()` in training loop
   - Better CUDA cache management

3. **N-turn support (N > 2):**
   - Current inference is hardcoded to 2 turns
   - Dataset supports arbitrary turns, just need to extend inference

---

## References

- **IRG Paper:** [Interleaving Reasoning for Better Text-to-Image Generation](https://arxiv.org/abs/2509.06945)
- **BAGEL Paper:** [Emerging Properties in Unified Multimodal Pretraining](https://arxiv.org/abs/2505.14683)
- **Comparison Doc:** See `BAGEL_vs_IRG_Code_Comparison.md` for detailed code-level comparison

---

**Questions or Issues?**
- Check existing BAGEL documentation in `docs/`
- Compare with IRG's `Interleaving-Reasoning-Generation/SFT/` for reference implementation

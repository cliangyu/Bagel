# Token Capacity Analysis for BAGEL

This document analyzes the token capacity and sequence packing for BAGEL's multi-stage training strategy.

## Overview

BAGEL uses different sequence lengths and image resolutions across training stages:

| Stage | Sequence Length | Context Window | Generation Resolution | Understanding Resolution |
|-------|----------------|----------------|---------------------|-------------------------|
| Alignment | 32K-36K | 16K | N/A (caption only) | 378×378 (fixed) |
| Pre-Training | 32K-36K | 16K | 256-512px | 224-980px |
| Continued Training | 40K-45K | 40K | 512-1024px | 378-980px |
| Supervised Fine-Tuning | 40K-45K | 40K | 512-1024px | 378-980px |

## Token Computation Methods

### Understanding Images (ViT Patches)

Understanding images use Vision Transformer patch-based tokenization:

```python
# From data/data_utils.py:43-50
tokens_per_image = (image_height // patch_size) × (image_width // patch_size)
```

**Configuration:**
- Default patch size: 14px
- Max patches per side: 70
- Special tokens: `<|vision_start|>` and `<|vision_end|>` (2 tokens)

**Token counts by resolution:**

| Resolution | Patches | Tokens | + Special Tokens |
|-----------|---------|--------|------------------|
| 224×224 | 16×16 | 256 | 258 |
| 378×378 | 27×27 | 729 | 731 |
| 448×448 | 32×32 | 1,024 | 1,026 |
| 672×672 | 48×48 | 2,304 | 2,306 |
| 980×980 | 70×70 | 4,900 | 4,902 |

### Generation Images (VAE Latents)

Generation images use VAE latent tokens:

```python
# From data/dataset_base.py:420-424
h = image_height // vae_image_downsample  # downsample = 16
w = image_width // vae_image_downsample
num_img_tokens = w × h
```

**Configuration:**
- VAE downsample factor: 16 (latent_patch_size=2 × vae.downsample=8)
- Pre-training max_latent_size: 32
- CT/SFT max_latent_size: 64
- No special tokens added

**Token counts by resolution:**

#### Pre-Training Stage (256-512px)

| Resolution | Latent Grid | Tokens |
|-----------|-------------|--------|
| 256×256 | 16×16 | 256 |
| 256×512 | 16×32 | 512 |
| 384×512 | 24×32 | 768 |
| 512×512 | 32×32 | 1,024 |

**Average:** ~400-500 tokens/image

#### CT/SFT Stage (512-1024px)

| Resolution | Latent Grid | Tokens |
|-----------|-------------|--------|
| 512×512 | 32×32 | 1,024 |
| 512×1024 | 32×64 | 2,048 |
| 768×1024 | 48×64 | 3,072 |
| 1024×1024 | 64×64 | 4,096 |

**Average:** ~2,000-2,500 tokens/image

## Capacity Estimates

### Sequence Length 36,864 (Understanding Images)

Using 224×224 resolution (258 tokens/image):

| Configuration | Images | Text Tokens | Total |
|--------------|--------|-------------|-------|
| Image-only | 142 | 228 | 36,636 |
| Balanced | 50 | 23,964 | 36,764 |
| Text-heavy | 10 | 34,284 | 36,864 |

### Alternating Pattern: `image - 200 text - image - 200 text - ...`

#### Pre-Training (32K-36K tokens, generation images)

Using **400 tokens/image** (typical):

| Sequence Length | Images | Text Tokens | Total Tokens |
|----------------|--------|-------------|--------------|
| 32K | 53 | 10,600 | 31,800 |
| 36K | 60 | 12,000 | 36,000 |

Using **512 tokens/image** (conservative):

| Sequence Length | Images | Text Tokens | Total Tokens |
|----------------|--------|-------------|--------------|
| 32K | 44 | 8,800 | 31,680 |
| 36K | 50 | 10,000 | 35,600 |

#### CT/SFT Stage (40K-45K tokens, generation images)

Using **2,000 tokens/image** (typical):

| Sequence Length | Images | Text Tokens | Total Tokens |
|----------------|--------|-------------|--------------|
| 40K | 18 | 3,600 | 39,600 |
| 45K | 20 | 4,000 | 44,000 |

Using **1,024 tokens/image** (small, 512×512):

| Sequence Length | Images | Text Tokens | Total Tokens |
|----------------|--------|-------------|--------------|
| 40K | 32 | 6,400 | 39,168 |
| 45K | 36 | 7,200 | 43,776 |

Using **2,500 tokens/image** (large, 768×1024):

| Sequence Length | Images | Text Tokens | Total Tokens |
|----------------|--------|-------------|--------------|
| 40K | 14 | 2,800 | 37,800 |
| 45K | 16 | 3,200 | 43,200 |

## Key Insights

1. **Generation images consume significantly more tokens than understanding images** due to dense VAE latent representation (÷16 vs ÷14 and no patch overlap).

2. **Why longer sequences in CT/SFT?** The increase from 32K-36K to 40K-45K tokens is necessary because:
   - Generation resolution increases from 256-512px to 512-1024px
   - This 2×-4× increase in image area translates to 4×-16× increase in token count
   - Higher-resolution generation images (512×1024 = 2,048 tokens) leave less room for text and multiple images

3. **Pre-training efficiency:** At 32K-36K tokens, pre-training can pack **50-60 generation images** with reasonable text prompts, enabling efficient multi-image learning.

4. **CT/SFT trade-off:** At 40K-45K tokens with high-resolution generation, only **18-20 images** fit in alternating sequences, focusing on quality over quantity.

5. **Understanding tasks are more token-efficient:** A 378×378 understanding image uses ~731 tokens vs a 512×512 generation image at 1,024 tokens.

## Configuration References

Key parameters from codebase:

```python
# data/dataset_base.py:30-42
vae_image_downsample = 16
max_latent_size = 32  # Pre-training: 32, CT/SFT: 64
vit_patch_size = 14
max_num_patch_per_side = 70

# modeling/bagel/bagel.py:35-36
latent_patch_size = 2
max_latent_size = 32  # or 64 for fine-tuning
```

See `/home/user/Bagel/TRAIN.md:105` for full parameter descriptions.

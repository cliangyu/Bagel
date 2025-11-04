# Improved Auto-Interleaved Inference with Proper Dual CFG

## Overview

This script implements proper multi-turn interleaved text-image generation with the dual CFG strategy as described in the Interleaving-Reasoning-Generation repository documentation (`/home/leonlc/Interleaving-Reasoning-Generation/CLAUDE.md`).

## Key Improvements Over Previous Implementation

### 1. **Proper 3-Context Dual CFG Strategy**

The script correctly implements the dual CFG approach for Turn 2+:

**Turn 1: Single CFG**
- Main context: `System → User Prompt → Think1 → Image1`
- CFG context: `System only → Image1`
- CFG parameters:
  - `cfg_text_scale=4.0`
  - `cfg_interval=[0.4, 1.0]` (apply CFG from 40%-100% of diffusion steps)
  - `cfg_renorm_type="global"`

**Turn 2+: Dual CFG**
- Main context (conditional): `... → Image(N-1) [VAE+ViT] → ThinkN → ImageN`
- CFG Text context: `... → Image(N-1) [VAE+ViT] → ImageN` (has image, NO ThinkN)
- CFG Img context: `System → User → Think1 → ... → ThinkN → ImageN` (has ThinkN, NO images)
- CFG parameters:
  - `cfg_text_scale=4.0`
  - `cfg_img_scale=2.0` ← **Dual CFG with image guidance**
  - `cfg_interval=[0.0, 1.0]` (apply across ALL diffusion steps)
  - `cfg_type="serial_text_img"` (apply text CFG first, then image CFG)
  - `cfg_renorm_type="text_channel"`

### 2. **Dual Image Encoding**

Previous images are properly encoded with **both**:
1. **VAE encoder** via `model.prepare_vae_images()` → `model.forward_cache_update_vae()` (for generation conditioning)
2. **ViT encoder** via `model.prepare_vit_images()` → `model.forward_cache_update_vit()` (for understanding)

This dual encoding enables the model to both understand and condition on previous images.

### 3. **Context Management**

The script maintains proper context history:
- Stores original prompt for building cfg_img context
- Maintains all thinking texts
- Builds cfg_img context from scratch for each turn (text-only, no images)

## Dual CFG Formula

With `cfg_type="serial_text_img"`:

```python
Step 1 (Text CFG with scale=4.0):
  temp = cfg_text_branch + 4.0 × (main_branch - cfg_text_branch)
  # Pushes toward ThinkN (main has it, cfg_text doesn't)

Step 2 (Image CFG with scale=2.0):
  final = cfg_img_branch + 2.0 × (temp - cfg_img_branch)
  # Pushes toward Image(N-1) conditioning (temp has it, cfg_img doesn't)
```

**Result**: ImageN follows ThinkN reasoning AND maintains visual coherence with Image(N-1).

## Usage

### Prerequisites

1. **Download the BAGEL-7B-MoT model** from HuggingFace:

```bash
# Download model
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='ByteDance-Seed/BAGEL-7B-MoT',
    local_dir='models/BAGEL-7B-MoT',
    local_dir_use_symlinks=False
)
"
```

2. **Ensure dependencies are installed**:

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

### Running the Script

```bash
python scripts/improved_auto_interleave.py \
  --model_path models/BAGEL-7B-MoT \
  --prompt "A perfectly symmetrical dinner table viewed from above, with exactly 8 identical wine glasses arranged in a precise octagon, each glass casting a different colored shadow (red, blue, green, yellow, purple, orange, pink, white), with 3 lit candles of varying heights in the center forming a triangle, 2 identical forks placed at 45-degree angles flanking each candle, and 12 rose petals scattered in a specific spiral pattern between the glasses." \
  --num_turns 3 \
  --output_md multi_turn_results.md \
  --resolution 1024 \
  --num_timesteps 50 \
  --gpu_ids 0 \
  --seed 42
```

### Command-Line Arguments

- `--model_path`: Path to BAGEL model directory (required)
- `--prompt`: Initial prompt for generation (default: dinner table example)
- `--num_turns`: Number of turns (images) to generate (default: 3)
- `--output_md`: Output markdown file for visualization (default: multi_turn_results.md)
- `--resolution`: Image resolution (default: 1024)
- `--num_timesteps`: Number of diffusion timesteps (default: 50)
- `--gpu_ids`: GPU IDs to use, comma-separated (default: "0")
- `--seed`: Random seed for reproducibility (default: 42)

## Output

The script generates:

1. **Images**: `turn_1_image.png`, `turn_2_image.png`, etc.
2. **Markdown file**: Contains thinking process and images for each turn

Example `multi_turn_results.md`:

```markdown
# Auto-Interleaved Multi-Turn Generation Results

## Initial Prompt
A perfectly symmetrical dinner table...

## Generation Results

### Turn 1

**Thinking Process:**
```
<think>Initial planning and analysis...</think>
```

**Generated Image:**
![Turn 1 Image](turn_1_image.png)

---

### Turn 2

**Thinking Process:**
```
<think>Analyzing previous image, identifying improvements...</think>
```

**Generated Image:**
![Turn 2 Image](turn_2_image.png)

---
```

## Implementation Details

### File: `scripts/improved_auto_interleave.py`

**Key Classes:**

1. **`ImprovedAutoInterleaveInferencer`**
   - `generate_turn_1()`: Generates first turn with single CFG
   - `generate_turn_n()`: Generates turn N≥2 with dual CFG
   - `generate_multi_turn()`: Orchestrates multi-turn generation

2. **Helper Functions:**
   - `move_generation_input_to_device()`: Moves tensors to device with consistent dtype
   - `save_results_to_markdown()`: Saves results to markdown file

### Context Structure

**Turn 1:**
```
past_key_values: System → User Prompt → Think1 (→ Image1 tokens added during generation)
cfg_text_past_key_values: System only
```

**Turn 2:**
```
past_key_values: ... → Image1[VAE] → Image1[ViT] → Think2 (→ Image2)
cfg_text_past_key_values: ... → Image1[VAE] → Image1[ViT] (frozen before Think2)
cfg_img_past_key_values: System → User → Think1 → Think2 (no images!)
```

**Turn N (N≥3):**
```
past_key_values: ... → Image(N-1)[VAE] → Image(N-1)[ViT] → ThinkN (→ ImageN)
cfg_text_past_key_values: ... → Image(N-1)[VAE] → Image(N-1)[ViT] (frozen before ThinkN)
cfg_img_past_key_values: System → User → Think1 → ... → ThinkN (no images!)
```

## References

- **IRG Documentation**: `/home/leonlc/Interleaving-Reasoning-Generation/CLAUDE.md`
- **IRG Implementation**: `/home/leonlc/Interleaving-Reasoning-Generation/eval/multi_turn/tiif/tiif_multi_turn_gen.py`
- **BAGEL HuggingFace**: https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT

## Design Principles for N-Turn Generation

1. **Markovian Visual Conditioning**: Only condition on Image(N-1), not all historical images (avoids memory explosion)
2. **Full Text History**: Maintain all thinking steps in context
3. **Consistent Dual CFG**: Use same strategy for all turns N ≥ 2
4. **Dual Encoding**: Always encode previous images with both VAE and ViT

## Troubleshooting

### Model Not Found

If you get `FileNotFoundError: llm_config.json`, download the model first:

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='ByteDance-Seed/BAGEL-7B-MoT',
    local_dir='models/BAGEL-7B-MoT',
    local_dir_use_symlinks=False
)
"
```

### Out of Memory

- Reduce `--resolution` (e.g., 512 or 768)
- Reduce `--num_timesteps` (e.g., 30 or 40)
- Use fewer turns (`--num_turns 2`)

### Import Errors

Ensure you're running from the Bagel repository root:

```bash
cd /path/to/Bagel
python scripts/improved_auto_interleave.py ...
```

## Next Steps

Once you have the model downloaded, you can:

1. **Test with the example prompt** (dinner table)
2. **Try your own prompts** for multi-turn generation
3. **Adjust CFG scales** to control generation fidelity
4. **Experiment with different numbers of turns** (2-5 recommended)
5. **Modify the system prompt** to change the thinking style

## Example Commands

```bash
# Quick test (2 turns, lower resolution)
python scripts/improved_auto_interleave.py \
  --model_path models/BAGEL-7B-MoT \
  --prompt "A futuristic cityscape at sunset" \
  --num_turns 2 \
  --resolution 768 \
  --num_timesteps 30 \
  --output_md quick_test.md

# High quality (3 turns, full resolution)
python scripts/improved_auto_interleave.py \
  --model_path models/BAGEL-7B-MoT \
  --prompt "A magical forest with glowing mushrooms" \
  --num_turns 3 \
  --resolution 1024 \
  --num_timesteps 50 \
  --output_md high_quality.md

# Long sequence (5 turns)
python scripts/improved_auto_interleave.py \
  --model_path models/BAGEL-7B-MoT \
  --prompt "A serene Japanese garden" \
  --num_turns 5 \
  --resolution 1024 \
  --num_timesteps 50 \
  --output_md long_sequence.md
```

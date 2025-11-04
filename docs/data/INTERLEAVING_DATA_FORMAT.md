# Interleaving Data Format Design

Comprehensive guide for creating training data for automatic interleaved text-image sequence generation in BAGEL.

---

## Table of Contents

1. [Overview](#overview)
2. [Design Principles](#design-principles)
3. [Special Token Handling](#special-token-handling)
4. [Data Format Specification](#data-format-specification)
5. [Use Case 1: Pure Generation Sequences](#use-case-1-pure-generation-sequences)
6. [Use Case 2: Editing Sequences](#use-case-2-editing-sequences)
7. [Implementation Guidelines](#implementation-guidelines)
8. [Comparison with Existing Formats](#comparison-with-existing-formats)
9. [Best Practices](#best-practices)
10. [Code Examples](#code-examples)

---

## Overview

The interleaving data format enables BAGEL to learn **automatic alternating text-image sequence generation** through training data that follows the pattern:

```
text → image → text → image → text → image ...
```

**Key Innovation:** Training data includes **refinement prompts** (e.g., "let's refine", "add more detail") between images, teaching the model to:
1. Generate images after text prompts
2. Automatically generate refinement text after images
3. Continue the sequence for multiple iterations

**No keyword parsing required** - the model learns the alternating pattern from data structure.

---

## Design Principles

### Principle 1: Simple Alternation Pattern

**Decision:** Always alternate text → image → text → image

**Rationale:**
- Matches `generate_auto_sequence()` inference implementation
- No complex parsing or decision logic needed
- Training data structure dictates behavior
- Predictable and reliable

### Principle 2: Refinement Prompts in Training Data

**Decision:** Include refinement text between images in training sequences

**Examples:**
- "Let's refine this image"
- "Now let's add more detail"
- "Enhance the lighting and colors"
- "Make the final adjustments"

**Rationale:**
- Model learns to generate refinement prompts automatically
- Enables multi-turn generation without manual prompts
- Aligns with inference `generate_auto_sequence()` behavior

### Principle 3: Progressive Refinement

**Decision:** Each image in sequence builds on previous images

**Pattern:**
```
Initial prompt → Image₁ →
Refinement prompt → Image₂ (builds on Image₁) →
Refinement prompt → Image₃ (builds on Image₂)
```

**Rationale:**
- Natural multi-turn generation flow
- Each iteration improves on previous
- All previous images visible in context

### Principle 4: Mode-Aware Sequences

**Decision:** Different patterns for generation vs editing

**Generation mode:**
```
Text prompt → [thinking?] → Image₁ →
Refinement → [thinking?] → Image₂ →
Refinement → [thinking?] → Image₃
```

**Editing mode:**
```
Original image → Edit instruction → [thinking?] → Edited₁ →
Refinement → [thinking?] → Edited₂ →
Refinement → [thinking?] → Edited₃
```

---

## Special Token Handling

### The Four Special Tokens

BAGEL uses four special tokens that are **automatically added** by the model during training and inference:

| Token | Purpose | When Added | Loss Computed? |
|-------|---------|-----------|----------------|
| `<|im_start|>` | Start of text/conversation | Before text | No (usually) |
| `<|im_end|>` | End of text/conversation | After text | **Yes** (for token prediction) |
| `<|vision_start|>` | Start of image tokens | Before image | No |
| `<|vision_end|>` | End of image tokens | After image | **Yes** (for token prediction) |

### Critical: Token Prediction Training

**The `<|im_end|>` token can predict the next token:**

```python
# Example from step_by_step_data_gen.py:165-167
next_token_label = self.start_of_image

data = self._add_text(
    data,
    step_text,
    need_loss=True,
    enable_cfg=True,
    next_token_label=next_token_label  # <|im_end|> predicts <|vision_start|>
)
```

**Sequence in training:**
```
<|im_start|> Generate a cat <|im_end|> <|vision_start|> [VAE tokens] <|vision_end|>
                                 ↑__________________|
                            This token predicts this token
```

**Why this matters:**
- Model learns when to transition from text → image
- Enables automatic modality switching
- `special_token_loss=1` and `special_token_label=start_of_image` train this

### Token Wrapping Rules

**Location:** `data/dataset_base.py:338-446`

#### Text Wrapping (lines 338-346):
```python
# Raw text: "Generate a cat"
# Becomes:  [<|im_start|>] + [text_tokens] + [<|im_end|>]

data['sequence_plan'].append({
    'type': 'text',
    'enable_cfg': int(enable_cfg),
    'loss': int(need_loss),
    'special_token_loss': 1,  # <|im_end|> has loss
    'special_token_label': next_token_label,  # What it should predict
})
```

#### ViT Image Wrapping (lines 359-389):
```python
# Raw image tensor
# Becomes: [<|vision_start|>] + [vit_tokens] + [<|vision_end|>]

data['sequence_plan'].append({
    'type': 'vit_image',
    'enable_cfg': enable_cfg,
    'loss': 0,  # Understanding images don't have generation loss
    'special_token_loss': 0,
    'special_token_label': None,
})
```

#### VAE Image Wrapping (lines 404-446):
```python
# Raw image tensor
# Becomes: [<|vision_start|>] + [vae_tokens] + [<|vision_end|>]

data['sequence_plan'].append({
    'type': 'vae_image',
    'enable_cfg': enable_cfg,
    'loss': 1,  # Generation images have MSE loss
    'special_token_loss': 0,
    'special_token_label': None,
})
```

### Three-Token System for Images

**Critical concept:** Each image can appear in up to **three forms** in a sequence:

1. **Noised VAE** (`need_loss=True, need_vae=False`): For generation with MSE loss
2. **Clean VAE** (`need_loss=False, need_vae=True`): t=0 conditioning for next image
3. **ViT** (`need_vit=True`): For semantic understanding

**Example from editing dataset (edit_dataset.py:56-63):**
```python
# Intermediate image in sequence
data = self._add_image(
    data,
    image,
    need_loss=True,   # Noised VAE for generation (MSE loss)
    need_vae=True,    # Clean VAE for conditioning next step
    need_vit=True,    # ViT for understanding
)
```

**This creates THREE token sequences:**
```
<|vision_start|> [Noised VAE tokens (timestep=random)] <|vision_end|>
<|vision_start|> [Clean VAE tokens (timestep=-inf)] <|vision_end|>
<|vision_start|> [ViT tokens] <|vision_end|>
```

**Why three representations?**
- **Noised VAE:** Target for flow matching generation (MSE loss)
- **Clean VAE:** Conditioning signal for generating next image
- **ViT:** Semantic understanding for text generation

---

## Data Format Specification

### Raw Data Schema (JSONL)

```json
{
  "sequence_id": "unique_identifier",
  "mode": "generation" | "editing",
  "conversations": [
    {"from": "human", "value": "initial prompt"},
    {"from": "gpt", "value": "thinking text (optional)"},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "refinement prompt"},
    {"from": "gpt", "value": "thinking text (optional)"},
    {"from": "gpt", "value": "<image>"},
    ...
  ],
  "images": ["image1.jpg", "image2.jpg", ...],
  "input_image": "original.jpg"  // Only for editing mode
}
```

### Field Descriptions

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `sequence_id` | string | Yes | Unique identifier for this sequence |
| `mode` | string | Yes | "generation" or "editing" |
| `conversations` | list | Yes | Interleaved conversation turns |
| `images` | list | Yes | List of image filenames in generation order |
| `input_image` | string | No | Original image for editing (editing mode only) |

### Conversation Structure

**Each conversation turn has:**
```json
{
  "from": "human" | "gpt",
  "value": "text content or <image> placeholder"
}
```

**Rules:**
1. First turn: Always `from: "human"` with initial prompt
2. `<image>` placeholder: Replaced with actual image tensor during loading
3. Text between images: Refinement prompts generated by "gpt"
4. Optional thinking: Can precede image generation

---

## Use Case 1: Pure Generation Sequences

### Minimal Example (3 images, no thinking)

```json
{
  "sequence_id": "gen_001",
  "mode": "generation",
  "conversations": [
    {"from": "human", "value": "Create a magical forest scene"},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Let's enhance the lighting and add more magical elements"},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Now refine the final details and perfect the composition"},
    {"from": "gpt", "value": "<image>"}
  ],
  "images": ["forest_v1.jpg", "forest_v2.jpg", "forest_v3.jpg"]
}
```

**Sequence plan:**
```
Human prompt (no loss) →
Image₁ generation (VAE loss) →
Refinement text (loss) →
Image₂ generation (VAE loss) →
Refinement text (loss) →
Image₃ generation (VAE loss)
```

### With Chain-of-Thought

```json
{
  "sequence_id": "gen_002",
  "mode": "generation",
  "conversations": [
    {"from": "human", "value": "Create a magical forest scene"},
    {"from": "gpt", "value": "I'll create a detailed forest scene with glowing elements and mystical atmosphere."},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Let's enhance the lighting and add more magical elements"},
    {"from": "gpt", "value": "I'll intensify the glow effects and add floating particles of light."},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Now refine the final details and perfect the composition"},
    {"from": "gpt", "value": "I'll balance the color palette and add finishing touches to the magical ambiance."},
    {"from": "gpt", "value": "<image>"}
  ],
  "images": ["forest_v1.jpg", "forest_v2.jpg", "forest_v3.jpg"]
}
```

**Sequence plan:**
```
Human prompt (no loss) →
Thinking text (loss) →
Image₁ generation (VAE loss) →
Refinement text (loss) →
Thinking text (loss) →
Image₂ generation (VAE loss) →
Refinement text (loss) →
Thinking text (loss) →
Image₃ generation (VAE loss)
```

### Dataset Implementation

```python
class AutoInterleaveGenerationDataset(DistributedIterableDataset):
    def parse_generation_data(self, data_item, image_dir):
        """Parse pure generation interleaved sequence"""
        data = self._init_data()

        # 1. Add human prompt (no loss)
        human_conv = [c for c in data_item['conversations'] if c['from'] == 'human'][0]
        data = self._add_text(data, human_conv['value'], need_loss=False, enable_cfg=0)

        # 2. Process GPT responses (text and images)
        gpt_convs = [c for c in data_item['conversations'] if c['from'] == 'gpt']
        image_idx = 0

        for conv in gpt_convs:
            if '<image>' in conv['value']:
                # Image generation
                image_path = os.path.join(image_dir, data_item['images'][image_idx])
                image = pil_img2rgb(Image.open(image_path))

                # Determine if this is the last image
                is_last = (image_idx == len(data_item['images']) - 1)

                if is_last:
                    # Last image: only noised VAE for generation
                    data = self._add_image(
                        data, image,
                        need_loss=True,   # MSE loss
                        need_vae=False,   # No clean VAE (no next step)
                        need_vit=False,   # No ViT (no understanding needed)
                    )
                else:
                    # Intermediate image: all three representations
                    data = self._add_image(
                        data, image,
                        need_loss=True,   # MSE loss
                        need_vae=True,    # Clean VAE for next step
                        need_vit=True,    # ViT for understanding
                    )

                image_idx += 1
            else:
                # Text (thinking or refinement)
                # Predict <|vision_start|> after text if next is image
                next_is_image = (
                    gpt_convs.index(conv) + 1 < len(gpt_convs) and
                    '<image>' in gpt_convs[gpt_convs.index(conv) + 1]['value']
                )
                next_token_label = self.start_of_image if next_is_image else None

                data = self._add_text(
                    data,
                    conv['value'],
                    need_loss=True,  # GPT text has loss
                    enable_cfg=True,
                    next_token_label=next_token_label
                )

        return data
```

---

## Use Case 2: Editing Sequences

### Minimal Example (2 edits, no thinking)

```json
{
  "sequence_id": "edit_001",
  "mode": "editing",
  "input_image": "portrait_original.jpg",
  "conversations": [
    {"from": "human", "value": "Make the lighting warmer and add cinematic effects"},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Let's intensify the warm tones and enhance the cinematic look"},
    {"from": "gpt", "value": "<image>"}
  ],
  "images": ["portrait_edit1.jpg", "portrait_edit2.jpg"]
}
```

**Sequence plan:**
```
Original image (ViT + Clean VAE, no loss) →
Edit instruction (loss) →
Edited₁ (Noised VAE loss + Clean VAE + ViT) →
Refinement text (loss) →
Edited₂ (Noised VAE loss)
```

**Key difference from generation:**
- Input image at the start (conditioning)
- Edit instructions instead of generation prompts
- Each edit builds on full history (original + all edits)

### With Chain-of-Thought

```json
{
  "sequence_id": "edit_002",
  "mode": "editing",
  "input_image": "portrait_original.jpg",
  "conversations": [
    {"from": "human", "value": "Make the lighting warmer and add cinematic effects"},
    {"from": "gpt", "value": "I'll apply warm color grading and add bokeh effects for cinematic depth."},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": "Let's intensify the warm tones and enhance the cinematic look"},
    {"from": "gpt", "value": "I'll increase the warmth and strengthen the dramatic lighting effects."},
    {"from": "gpt", "value": "<image>"}
  ],
  "images": ["portrait_edit1.jpg", "portrait_edit2.jpg"]
}
```

### Dataset Implementation

```python
class AutoInterleaveEditingDataset(DistributedIterableDataset):
    def parse_editing_data(self, data_item, image_dir):
        """Parse editing interleaved sequence"""
        data = self._init_data()

        # 1. Add original image (conditioning only, no loss)
        input_image_path = os.path.join(image_dir, data_item['input_image'])
        input_image = pil_img2rgb(Image.open(input_image_path))
        data = self._add_image(
            data, input_image,
            need_loss=False,  # No generation loss
            need_vae=True,    # Clean VAE for conditioning
            need_vit=True,    # ViT for understanding
        )

        # 2. Add edit instruction (no loss)
        human_conv = [c for c in data_item['conversations'] if c['from'] == 'human'][0]
        data = self._add_text(data, human_conv['value'], need_loss=False, enable_cfg=0)

        # 3. Process GPT responses (text and images)
        gpt_convs = [c for c in data_item['conversations'] if c['from'] == 'gpt']
        image_idx = 0

        for conv in gpt_convs:
            if '<image>' in conv['value']:
                # Edited image
                image_path = os.path.join(image_dir, data_item['images'][image_idx])
                image = pil_img2rgb(Image.open(image_path))

                is_last = (image_idx == len(data_item['images']) - 1)

                if is_last:
                    data = self._add_image(
                        data, image,
                        need_loss=True,   # MSE loss
                        need_vae=False,   # No next step
                        need_vit=False,   # No understanding
                    )
                else:
                    data = self._add_image(
                        data, image,
                        need_loss=True,   # MSE loss
                        need_vae=True,    # For next edit
                        need_vit=True,    # For understanding
                    )

                image_idx += 1
            else:
                # Text (thinking or refinement)
                next_is_image = (
                    gpt_convs.index(conv) + 1 < len(gpt_convs) and
                    '<image>' in gpt_convs[gpt_convs.index(conv) + 1]['value']
                )
                next_token_label = self.start_of_image if next_is_image else None

                data = self._add_text(
                    data,
                    conv['value'],
                    need_loss=True,
                    enable_cfg=True,
                    next_token_label=next_token_label
                )

        return data
```

---

## Implementation Guidelines

### Step 1: Prepare Raw Images

```python
# Generation: Create progressive versions
images = [
    "forest_v1.jpg",  # Initial generation
    "forest_v2.jpg",  # Enhanced version
    "forest_v3.jpg",  # Final refined version
]

# Editing: Create progressive edits
input_image = "portrait_original.jpg"
edited_images = [
    "portrait_warm1.jpg",  # First edit
    "portrait_warm2.jpg",  # Further refined
]
```

### Step 2: Create Refinement Prompts

**Good refinement prompts:**
- "Let's enhance the details and improve the composition"
- "Now add more lighting effects and refine the colors"
- "Make final adjustments to perfect the image"
- "Intensify the effects and add finishing touches"
- "Refine the overall quality and balance"

**Bad refinement prompts:**
- "Next" (too vague)
- "Generate another image" (doesn't add value)
- "" (empty - model won't learn)

**Best practices:**
- Be specific about what to improve
- Progressive difficulty (minor → major refinements)
- Natural language (what a human would say)
- Varied vocabulary to avoid overfitting

### Step 3: Structure Conversations

**Pattern for 3 images with thinking:**
```python
conversations = [
    {"from": "human", "value": initial_prompt},
    {"from": "gpt", "value": thinking_1},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": refinement_1},
    {"from": "gpt", "value": thinking_2},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": refinement_2},
    {"from": "gpt", "value": thinking_3},
    {"from": "gpt", "value": "<image>"},
]
```

**Pattern for 2 images without thinking:**
```python
conversations = [
    {"from": "human", "value": initial_prompt},
    {"from": "gpt", "value": "<image>"},
    {"from": "gpt", "value": refinement_1},
    {"from": "gpt", "value": "<image>"},
]
```

### Step 4: Implement Dataset Class

**Key methods to implement:**

```python
class AutoInterleaveIterableDataset(DistributedIterableDataset):
    def _init_data(self):
        """Initialize data structure"""
        return {
            'sequence_plan': [],
            'text_ids_list': [],
            'image_tensor_list': [],
            'num_tokens': 0,
        }

    def _add_text(self, data, text, need_loss, enable_cfg=True, next_token_label=None):
        """Add text with special token prediction"""
        text_ids = self.tokenizer.encode(text)
        data['num_tokens'] += len(text_ids)
        data['text_ids_list'].append(text_ids)

        data['sequence_plan'].append({
            'type': 'text',
            'enable_cfg': int(enable_cfg),
            'loss': int(need_loss),
            'special_token_loss': 1 if next_token_label else 0,
            'special_token_label': next_token_label,
        })
        return data

    def _add_image(self, data, image, need_loss, need_vae, need_vit):
        """Add image with three-token system"""
        # Add noised VAE if need_loss
        if need_loss:
            data['sequence_plan'].append({
                'type': 'vae_image',
                'enable_cfg': 0,
                'loss': 1,
                'special_token_loss': 0,
                'special_token_label': None,
            })
            vae_tensor = self.transform(image)
            data['image_tensor_list'].append(vae_tensor)
            h, w = vae_tensor.shape[1:]
            data['num_tokens'] += (h * w) // self.transform.stride ** 2

        # Add clean VAE if need_vae
        if need_vae:
            data['sequence_plan'].append({
                'type': 'vae_image',
                'enable_cfg': 1,
                'loss': 0,  # Clean VAE, no loss
                'special_token_loss': 0,
                'special_token_label': None,
            })
            vae_tensor = self.transform(image)
            data['image_tensor_list'].append(vae_tensor)
            h, w = vae_tensor.shape[1:]
            data['num_tokens'] += (h * w) // self.transform.stride ** 2

        # Add ViT if need_vit
        if need_vit:
            data['sequence_plan'].append({
                'type': 'vit_image',
                'enable_cfg': 1,
                'loss': 0,
                'special_token_loss': 0,
                'special_token_label': None,
            })
            vit_tensor = self.vit_transform(image)
            data['image_tensor_list'].append(vit_tensor)
            h, w = vit_tensor.shape[1:]
            data['num_tokens'] += (h * w) // self.vit_transform.stride ** 2

        return data
```

### Step 5: Register Dataset

```python
# In data/__init__.py or registry
from .auto_interleave_dataset import (
    AutoInterleaveGenerationDataset,
    AutoInterleaveEditingDataset
)

DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'auto_interleave_gen': AutoInterleaveGenerationDataset,  # NEW
    'auto_interleave_edit': AutoInterleaveEditingDataset,     # NEW
}
```

### Step 6: Configure in YAML

```yaml
# data/configs/auto_interleave.yaml
auto_interleave_gen:
  dataset_names: [auto_gen]
  jsonl_path_list: ["/path/to/generation_data.jsonl"]
  data_dir_list: ["/path/to/images/"]
  num_used_data: [100000]
  image_transform_args:
    image_stride: 16
    max_image_size: 1024
    min_image_size: 512
  vit_image_transform_args:
    image_stride: 14
    max_image_size: 518
  shuffle_lines: true
  weight: 1

auto_interleave_edit:
  dataset_names: [auto_edit]
  jsonl_path_list: ["/path/to/editing_data.jsonl"]
  data_dir_list: ["/path/to/images/"]
  num_used_data: [50000]
  image_transform_args:
    image_stride: 16
    max_image_size: 1024
  vit_image_transform_args:
    image_stride: 14
    max_image_size: 518
  shuffle_lines: true
  weight: 1
```

---

## Comparison with Existing Formats

### vs `unified_edit` (Current Editing Format)

**Similarities:**
- Both use three-token system (Noised VAE, Clean VAE, ViT)
- Both support progressive editing
- Both use `need_loss`, `need_vae`, `need_vit` flags

**Differences:**

| Aspect | `unified_edit` | `auto_interleave_edit` |
|--------|---------------|------------------------|
| **Data storage** | Parquet (binary) | JSONL (text) |
| **Trajectory sampling** | Random 1-3 steps | Full sequence |
| **Modes** | Sequential or concatenated | Only sequential |
| **Refinement text** | Not included | **Explicitly included** |
| **Use case** | Single edit training | Multi-turn sequence training |

**Key innovation in `auto_interleave_edit`:**
- Includes refinement prompts between edits
- Trains model to generate refinement text automatically
- Enables `generate_auto_sequence()` inference

### vs `step_by_step_data_gen` (Current Generation Format)

**Similarities:**
- Both generate multiple images in sequence
- Both use ViT for understanding previous images
- Both train `<|im_end|>` to predict `<|vision_start|>`

**Differences:**

| Aspect | `step_by_step_data_gen` | `auto_interleave_gen` |
|--------|------------------------|---------------------|
| **Purpose** | Step-by-step reasoning | Progressive refinement |
| **Previous image** | ViT only (understanding) | ViT + Clean VAE (conditioning) |
| **Text content** | Step descriptions | Refinement prompts |
| **Pattern** | Problem-solving steps | Iterative improvement |

**Key innovation in `auto_interleave_gen`:**
- Focus on refinement vs reasoning
- Clean VAE conditioning for next image
- Simpler pattern (enhance vs solve)

### Summary Table

| Feature | T2I | VLM SFT | Unified Edit | Step-by-Step | **Auto Interleave** |
|---------|-----|---------|--------------|--------------|---------------------|
| Multiple images | ❌ | ✅ | ✅ | ✅ | ✅ |
| Progressive refinement | ❌ | ❌ | Partial | ❌ | ✅ |
| Refinement prompts | ❌ | ❌ | ❌ | ❌ | ✅ |
| Token prediction training | ❌ | ❌ | ❌ | ✅ | ✅ |
| Three-token system | ❌ | ❌ | ✅ | Partial | ✅ |
| Editing support | ❌ | ❌ | ✅ | ❌ | ✅ |
| Auto sequence generation | ❌ | ❌ | ❌ | ❌ | ✅ |

---

## Best Practices

### 1. Sequence Length

**Recommended:**
- **Training:** 2-4 images per sequence
- **Too short (1 image):** Doesn't teach multi-turn behavior
- **Too long (5+ images):** Risk of quality degradation

**Distribution:**
```python
sequence_lengths = {
    2: 0.4,  # 40% of data
    3: 0.4,  # 40% of data
    4: 0.2,  # 20% of data
}
```

### 2. Refinement Prompt Quality

**High-quality refinement prompts:**
```python
refinement_templates = [
    "Let's enhance the {aspect} and add more {detail}",
    "Now refine the {element} to improve {quality}",
    "Make adjustments to {feature} for better {outcome}",
    "Intensify the {effect} and perfect the {component}",
]

aspects = ["lighting", "colors", "details", "composition", "textures"]
details = ["depth", "realism", "atmosphere", "polish", "refinement"]
```

**Bad practices:**
- Copy-paste same prompt: "Refine the image" (every time)
- Empty prompts: Model won't learn
- Too vague: "Make it better"
- Too specific: "Adjust RGB(123, 45, 67) to RGB(130, 50, 72)"

### 3. Progressive Image Quality

**Ensure actual progression:**
- Image₁: Good but improvable
- Image₂: Noticeably better than Image₁
- Image₃: Best quality, refined version

**Validation:**
```python
# Check perceptual improvement
def validate_progression(images):
    for i in range(len(images) - 1):
        quality_i = measure_quality(images[i])
        quality_i1 = measure_quality(images[i+1])
        assert quality_i1 >= quality_i, f"Image {i+1} worse than image {i}"
```

### 4. Data Augmentation

**Caption variation (for generation):**
```python
initial_prompts = [
    "Create a magical forest scene",
    "Generate an enchanted forest with mystical elements",
    "Draw a fantasy forest landscape",
]
```

**Edit instruction variation (for editing):**
```python
edit_instructions = [
    "Make the lighting warmer",
    "Add warm color temperature",
    "Apply warm tones and golden hour lighting",
]
```

### 5. Think/No-Think Balance

**Recommended distribution:**
- 50% with chain-of-thought
- 50% without chain-of-thought

**Why?**
- Model learns both modes
- User can choose `think=True/False` at inference
- Reduces compute for simple tasks

### 6. Mode Distribution

**Recommended dataset composition:**
- 60% pure generation sequences
- 40% editing sequences

**Why?**
- Both use cases important
- Generation more common
- Editing requires good source images

### 7. Attention to Special Tokens

**Always set `next_token_label` correctly:**
```python
# Text before image: Predict <|vision_start|>
next_token_label = self.start_of_image

# Text before end: Predict None (implicit <|im_end|>)
next_token_label = None
```

**Common mistake:**
```python
# ❌ WRONG: Always set next_token_label
data = self._add_text(data, text, next_token_label=self.start_of_image)

# ✅ CORRECT: Only if next item is image
next_is_image = check_next_conversation_is_image()
next_token_label = self.start_of_image if next_is_image else None
data = self._add_text(data, text, next_token_label=next_token_label)
```

### 8. Image Representation Selection

**Last image in sequence:**
```python
# Only noised VAE (generation target)
data = self._add_image(
    data, image,
    need_loss=True,   # MSE loss
    need_vae=False,   # No conditioning needed
    need_vit=False,   # No understanding needed
)
```

**Intermediate images:**
```python
# All three: Noised VAE + Clean VAE + ViT
data = self._add_image(
    data, image,
    need_loss=True,   # MSE loss on noised
    need_vae=True,    # Clean VAE for next step
    need_vit=True,    # ViT for understanding
)
```

**Input image (editing only):**
```python
# Clean VAE + ViT (conditioning only)
data = self._add_image(
    data, image,
    need_loss=False,  # No generation loss
    need_vae=True,    # Conditioning
    need_vit=True,    # Understanding
)
```

---

## Code Examples

### Example 1: Generate Training Data from Synthetic Pipeline

```python
import json
from pathlib import Path

def create_generation_sequence(
    initial_prompt,
    images,
    refinement_prompts,
    thinking_texts=None,
    output_jsonl="data.jsonl",
    image_dir="images/"
):
    """
    Create interleaved generation training data.

    Args:
        initial_prompt: Starting text prompt
        images: List of progressively refined images [img1, img2, img3]
        refinement_prompts: List of refinement texts (len = len(images) - 1)
        thinking_texts: Optional list of thinking texts (len = len(images))
        output_jsonl: Output JSONL file path
        image_dir: Directory to save images
    """
    Path(image_dir).mkdir(exist_ok=True)

    # Save images
    image_files = []
    for i, img in enumerate(images):
        filename = f"gen_{len(data):06d}_v{i+1}.jpg"
        img.save(Path(image_dir) / filename)
        image_files.append(filename)

    # Build conversations
    conversations = [
        {"from": "human", "value": initial_prompt}
    ]

    for i in range(len(images)):
        # Add thinking if provided
        if thinking_texts and i < len(thinking_texts):
            conversations.append({
                "from": "gpt",
                "value": thinking_texts[i]
            })

        # Add image placeholder
        conversations.append({
            "from": "gpt",
            "value": "<image>"
        })

        # Add refinement prompt (except after last image)
        if i < len(refinement_prompts):
            conversations.append({
                "from": "gpt",
                "value": refinement_prompts[i]
            })

    # Create data entry
    data_entry = {
        "sequence_id": f"gen_{len(data):06d}",
        "mode": "generation",
        "conversations": conversations,
        "images": image_files
    }

    # Append to JSONL
    with open(output_jsonl, 'a') as f:
        f.write(json.dumps(data_entry) + '\n')

# Usage
from PIL import Image

images = [
    Image.open("forest_v1.jpg"),
    Image.open("forest_v2.jpg"),
    Image.open("forest_v3.jpg"),
]

refinement_prompts = [
    "Let's enhance the magical lighting and add more glowing elements",
    "Now refine the final details and perfect the mystical atmosphere",
]

thinking_texts = [
    "I'll create a detailed forest scene with ethereal lighting",
    "I'll intensify the glow effects and add magical particles",
    "I'll balance the composition and add finishing touches",
]

create_generation_sequence(
    initial_prompt="Create a magical forest scene",
    images=images,
    refinement_prompts=refinement_prompts,
    thinking_texts=thinking_texts,
)
```

### Example 2: Generate Editing Data from Image Pairs

```python
def create_editing_sequence(
    input_image,
    edit_instruction,
    edited_images,
    refinement_prompts,
    thinking_texts=None,
    output_jsonl="edit_data.jsonl",
    image_dir="images/"
):
    """
    Create interleaved editing training data.

    Args:
        input_image: Original image
        edit_instruction: Initial editing instruction
        edited_images: List of progressively edited versions
        refinement_prompts: List of refinement texts
        thinking_texts: Optional thinking texts
        output_jsonl: Output JSONL file path
        image_dir: Directory to save images
    """
    Path(image_dir).mkdir(exist_ok=True)

    # Save input image
    sequence_id = f"edit_{get_next_id():06d}"
    input_filename = f"{sequence_id}_original.jpg"
    input_image.save(Path(image_dir) / input_filename)

    # Save edited images
    image_files = []
    for i, img in enumerate(edited_images):
        filename = f"{sequence_id}_edit{i+1}.jpg"
        img.save(Path(image_dir) / filename)
        image_files.append(filename)

    # Build conversations
    conversations = [
        {"from": "human", "value": edit_instruction}
    ]

    for i in range(len(edited_images)):
        # Add thinking if provided
        if thinking_texts and i < len(thinking_texts):
            conversations.append({
                "from": "gpt",
                "value": thinking_texts[i]
            })

        # Add image placeholder
        conversations.append({
            "from": "gpt",
            "value": "<image>"
        })

        # Add refinement prompt (except after last image)
        if i < len(refinement_prompts):
            conversations.append({
                "from": "gpt",
                "value": refinement_prompts[i]
            })

    # Create data entry
    data_entry = {
        "sequence_id": sequence_id,
        "mode": "editing",
        "input_image": input_filename,
        "conversations": conversations,
        "images": image_files
    }

    # Append to JSONL
    with open(output_jsonl, 'a') as f:
        f.write(json.dumps(data_entry) + '\n')

# Usage
original = Image.open("portrait.jpg")
edited = [
    Image.open("portrait_warm1.jpg"),
    Image.open("portrait_warm2.jpg"),
]

create_editing_sequence(
    input_image=original,
    edit_instruction="Make the lighting warmer and add cinematic effects",
    edited_images=edited,
    refinement_prompts=[
        "Let's intensify the warm tones and enhance the cinematic look"
    ],
    thinking_texts=[
        "I'll apply warm color grading and add depth of field",
        "I'll increase warmth and strengthen dramatic lighting",
    ]
)
```

### Example 3: Batch Processing

```python
def batch_create_sequences(data_list, mode='generation'):
    """
    Batch create training sequences.

    Args:
        data_list: List of dicts with keys:
            - 'prompt': Initial prompt
            - 'images': List of images
            - 'refinements': List of refinement prompts
            - 'thinking': Optional list of thinking texts
        mode: 'generation' or 'editing'
    """
    for i, data in enumerate(data_list):
        print(f"Processing {i+1}/{len(data_list)}...")

        if mode == 'generation':
            create_generation_sequence(
                initial_prompt=data['prompt'],
                images=data['images'],
                refinement_prompts=data['refinements'],
                thinking_texts=data.get('thinking'),
            )
        else:  # editing
            create_editing_sequence(
                input_image=data['input_image'],
                edit_instruction=data['prompt'],
                edited_images=data['images'],
                refinement_prompts=data['refinements'],
                thinking_texts=data.get('thinking'),
            )

# Usage
generation_data = [
    {
        'prompt': "Create a magical forest",
        'images': [forest1, forest2, forest3],
        'refinements': ["Enhance lighting", "Final refinements"],
        'thinking': ["Creating scene", "Adding glow", "Perfecting"],
    },
    # ... more data
]

batch_create_sequences(generation_data, mode='generation')
```

---

## Summary

The interleaving data format enables **automatic text-image sequence generation** through:

1. **Simple alternation pattern:** text → image → text → image
2. **Refinement prompts in training data:** Model learns to generate them
3. **Three-token system:** Noised VAE, Clean VAE, ViT for each image
4. **Special token prediction:** `<|im_end|>` predicts `<|vision_start|>`
5. **Progressive refinement:** Each image builds on previous

**Key innovations:**
- ✅ No keyword parsing needed
- ✅ Training data structure dictates behavior
- ✅ Enables `generate_auto_sequence()` inference
- ✅ Supports both generation and editing
- ✅ Automatic refinement text generation

**Alignment with inference:**
```python
# Training teaches this pattern
text → image → refinement_text → image → refinement_text → image

# Inference follows this pattern
auto_inferencer.add_to_context("Initial prompt")
outputs = auto_inferencer.generate_auto_sequence(num_images=3, think=True)
# Returns: [thinking_1, image_1, refinement_1, thinking_2, image_2, refinement_2, thinking_3, image_3]
```

This completes the design for automatic interleaved text-image sequence generation in BAGEL! 🎉

---

## See Also

- [AUTO_SEQUENCE_GENERATION_GUIDE.md](../inference/AUTO_SEQUENCE_GENERATION_GUIDE.md) - Inference usage guide
- [IMPLEMENTATION_SUMMARY.md](../inference/IMPLEMENTATION_SUMMARY.md) - Implementation details
- [DATASET_TYPES_REFERENCE.md](DATASET_TYPES_REFERENCE.md) - Existing dataset formats
- [SPECIAL_TOKENS_AND_EXECUTION_PATHS.md](../inference/SPECIAL_TOKENS_AND_EXECUTION_PATHS.md) - Special token mechanics

---

**Created:** 2025-11-01
**Author:** Design by leonlc and Claude Code (Sonnet 4.5)
**Repository:** BAGEL (ByteDance-Seed)

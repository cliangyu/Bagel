# Data prepration

We provide data examples for **T2I**, **Editing**, and **VLM** tasks. The T2I dataset is generated using [FLUX.1‑dev](https://huggingface.co/black-forest-labs/FLUX.1-dev); the editing examples are randomly sampled from [SEED‑Data‑Edit‑Part3](https://huggingface.co/datasets/AILab-CVC/SEED-Data-Edit-Part2-3); and the VLM set is sourced from [LLaVA‑OneVision‑Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data).

We offer examples in both raw-image folder and parquet shard formats. For other data formats, you can use our dataset code as a template and extend it as needed.


1. **Download the sample dataset**

   ```bash
   wget -O bagel_example.zip \
     https://lf3-static.bytednsdoc.com/obj/eden-cn/nuhojubrps/bagel_example.zip
   unzip bagel_example.zip -d /data
   ```
2. **Expected hierarchy**

   ```text
   bagel_example
   ├── t2i/                           # text-to-image (parquet)
   ├── editing/                       # image editing (parquet)
   │   ├── seedxedit_multi/
   │   └── parquet_info/
   └── vlm/
       ├── images/                    # JPEG / PNG frames
       └── llava_ov_si.jsonl          # vision‑language SFT conversations
   ```
3. Edit every `your_data_path` placeholder in **`data/dataset_info.py`**.
4. *(Optional)*  Extend `DATASET_INFO` with your own parquet shards or JSONL files to mix extra data.

---

# Training

The baseline training recipe looks like this (replace environment variables with real paths or values):

```shell
# Pre-training
torchrun \
  --nnodes=$num_nodes \
  --node_rank=$node_rank \
  --nproc_per_node=8 \
  --master_addr=$master_addr \
  --master_port=$master_port \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/example.yaml \
  --llm_path $llm_path \
  --vae_path $vae_path \
  --vit_path $vit_path \
  --layer_module Qwen2MoTDecoderLayer \
  --use_flex True \
  --resume_from $resume_from \
  --results_dir $output_path \
  --checkpoint_dir $ckpt_path \
  --max_latent_size 64  # 32 for low-resolution pre-training

# Fine-tuning
torchrun \
  --nnodes=$num_nodes \
  --node_rank=$node_rank \
  --nproc_per_node=8 \
  --master_addr=$master_addr \
  --master_port=$master_port \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/example.yaml \
  --model_path $model_path \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume-from $model_path \
  --finetune_from_hf True \
  --auto_resume True \
  --resume-model-only True \
  --finetune-from-ema True \
  --log_every 1 \
  --lr 2e-5 \
  --num_worker 1 \
  --expected_num_tokens 10240 \
  --max_num_tokens 11520 \
  --max_num_tokens_per_sample 10240
```

- **When fine-tuning BAGEL, set `max_latent_size=64` to ensure the correct pretrained weights are loaded.** If this is not set, an out-of-bounds error may occur.
- The total value of `num_used_data` should be greater than `NUM_GPUS × NUM_WORKERS`. (For toy data, use `num_worker=1`.)
- For T2I-only fine-tuning, set `visual_und=False`. For VLM-only fine-tuning, set `visual_gen=False`.
- For debugging purposes, use smaller values for `expected_num_tokens`, `max_num_tokens`, and `max_num_tokens_per_sample`.
- When fine-tuning on toy data, the loss behaves as follows:
    ```shell
    [2025-05-25 17:01:37] (step=0000000) Train Loss mse: 0.4063, Train Loss ce: 0.5504, Train Steps/Sec: 0.01, 
    [2025-05-25 17:01:40] (step=0000001) Train Loss mse: 0.4121, Train Loss ce: 0.8152, Train Steps/Sec: 0.44, 
    [2025-05-25 17:01:42] (step=0000002) Train Loss mse: 0.3876, Train Loss ce: 1.3411, Train Steps/Sec: 0.40, 
    [2025-05-25 17:01:45] (step=0000003) Train Loss mse: 0.3825, Train Loss ce: 0.7360, Train Steps/Sec: 0.44, 
    ```


You are encouraged to adjust any of these hyperparameters to fit your GPU budget and the scale of your dataset. If you encounter any issues, please open an issue for assistance. 🎉


## Model config


| Argument                     | Default                                     | Description                                                     |
| ---------------------------- | ------------------------------------------- | --------------------------------------------------------------- |
| `llm_path`                   | `hf/Qwen2.5-0.5B-Instruct`                  | Language‑model backbone (HuggingFace repo or local folder).     |
| `vae_path`                   | `flux/vae/ae.safetensors`                   | Pre‑trained VAE checkpoint for latent diffusion.                |
| `vit_path`                   | `hf/siglip-so400m-14-980-flash-attn2-navit` | SigLIP ViT used for image understanding.                        |
| `max_latent_size`            | `32`                                        | Maximum latent grid side; defines highest generable resolution. |
| `latent_patch_size`          | `2`                                         | VAE pixels represented by one latent patch.                     |
| `vit_max_num_patch_per_side` | `70`                                        | Max ViT patches per image side after resizing.                  |
| `text_cond_dropout_prob`     | `0.1`                                       | Probability to drop text conditioning while training.           |
| `vae_cond_dropout_prob`      | `0.3`                                       | Dropout on VAE latent inputs.                                   |
| `vit_cond_dropout_prob`      | `0.3`                                       | Dropout on visual features.                                     |

*(See `ModelArguments` for many more options.)*


## Data config


| Argument                    | Default                     | Description                                               |
| --------------------------- | --------------------------- | --------------------------------------------------------- |
| `dataset_config_file`       | `data/configs/example.yaml` | YAML that groups datasets and assigns sampling weights.   |
| `num_workers`               | `4`                         | Background workers per rank for the PyTorch `DataLoader`. |
| `prefetch_factor`           | `2`                         | Batches pre‑fetched by each worker.                       |
| `max_num_tokens_per_sample` | `16384`                     | Skip raw samples longer than this.                        |
| `max_num_tokens`            | `36864`                     | Hard cap for a packed batch (prevents OOM).               |
| `max_buffer_size`           | `50`                        | Overflow buffer length for oversized samples.             |
| `data_seed`                 | `42`                        | Seed for reproducible shuffling and sampling.             |


## Training config

| Argument                               | Default                | Description                                            |
| -------------------------------------- | ---------------------- | ------------------------------------------------------ |
| `total_steps`                          | `500_000`              | Optimiser steps to run.                                |
| `lr`                                   | `1e-4`                 | Peak learning rate after warm‑up.                      |
| `lr_scheduler`                         | `constant`             | Learning‑rate schedule (`constant` or `cosine`).       |
| `warmup_steps`                         | `2000`                 | Linear warm‑up duration.                               |
| `ema`                                  | `0.9999`               | Exponential moving‑average decay for model weights.    |
| `max_grad_norm`                        | `1.0`                  | Gradient‑clipping threshold.                           |
| `save_every`                           | `2000`                 | Checkpoint frequency (steps).                          |
| `visual_gen / visual_und`              | `True`                 | Enable image generation / understanding branches.      |
| `freeze_llm / freeze_vit / freeze_vae` | `False / False / True` | Freeze selected modules to save VRAM or for ablations. |
| `use_flex`                             | `True` (in example)    | Enable FLEX packing for higher GPU utilisation.        |
| `sharding_strategy`                    | `HYBRID_SHARD`         | FSDP sharding mode.                                    |
| `num_shard`                            | `8`                    | Parameter shards per rank in HYBRID mode.              |

## Checkpoint and Resume config

Understanding checkpoint loading is critical for successful training. BAGEL supports two checkpoint formats and multiple resume modes.

### Checkpoint Formats

| Format | Detection | Location |
| ------ | --------- | -------- |
| **HuggingFace** | Contains `config.json`, `llm_config.json`, `vit_config.json`, `ae.safetensors` | Official BAGEL releases (e.g., BAGEL-7B-MoT) |
| **Sharded** | Contains `model/` directory with FSDP sharded states | Checkpoints saved during training |

### Resume Arguments

| Argument | Default | Description |
| -------- | ------- | ----------- |
| `finetune_from_hf` | `False` | **Load model structure from HuggingFace format.** When `True`, loads configs from `model_path` instead of component paths (`llm_path`, `vit_path`, `vae_path`). **Required when finetuning from BAGEL-7B-MoT or similar pretrained models.** |
| `resume_from` | `None` | **Explicit checkpoint path to resume from.** Can be either HuggingFace format or sharded checkpoint. Overrides `auto_resume`. |
| `resume_model_only` | `False` | **Load only model weights, reset training state.** When `True`: (1) Loads model weights from checkpoint, (2) Resets `train_step` to 0, (3) Ignores optimizer/scheduler states. **Use this for finetuning from pretrained models.** |
| `auto_resume` | `False` | **Automatically find and resume from latest checkpoint** in `checkpoint_dir`. If found, loads full training state (model + optimizer + scheduler + step). If not found, falls back to `resume_from`. |
| `finetune_from_ema` | `False` | **Load EMA weights instead of regular weights** when `resume_model_only=True`. EMA (Exponential Moving Average) weights are often smoother and better for inference, but regular weights may be better for continued training. |

### Common Training Scenarios

#### 1. Finetuning from Pretrained BAGEL (e.g., BAGEL-7B-MoT)

**Use case:** Start training from official pretrained model, beginning at step 0.

```bash
torchrun ... train/pretrain_unified_navit.py \
  --model_path /path/to/BAGEL-7B-MoT \
  --finetune_from_hf True \
  --resume_from /path/to/BAGEL-7B-MoT \
  --resume_model_only True \
  --finetune_from_ema False
```

**What happens:**
- ✅ Loads model configs from `model_path/llm_config.json`, `vit_config.json`
- ✅ Loads pretrained weights from `resume_from` (HuggingFace format)
- ✅ Starts training from step 0 with fresh optimizer
- ✅ Component paths (`llm_path`, `vit_path`, `vae_path`) are ignored for loading

#### 2. Continuing Training from Checkpoint

**Use case:** Resume training after interruption, continuing from previous step.

```bash
torchrun ... train/pretrain_unified_navit.py \
  --model_path /path/to/BAGEL-7B-MoT \
  --finetune_from_hf True \
  --checkpoint_dir /path/to/checkpoints \
  --auto_resume True
```

**What happens:**
- ✅ Finds latest checkpoint in `checkpoint_dir` (e.g., `0000010000/`)
- ✅ Loads model + optimizer + scheduler + training step
- ✅ Continues from step 10000 (not step 0)
- ✅ Preserves full training state

#### 3. Pretraining from Scratch

**Use case:** Train new model from random initialization.

```bash
torchrun ... train/pretrain_unified_navit.py \
  --llm_path hf/Qwen2.5-0.5B-Instruct \
  --vae_path flux/vae/ae.safetensors \
  --vit_path hf/siglip-so400m-14-980-flash-attn2-navit \
  --finetune_from_hf False
```

**What happens:**
- ✅ Loads LLM from `llm_path` using HuggingFace transformers
- ✅ Loads ViT from `vit_path` using HuggingFace transformers
- ✅ Loads VAE from `vae_path` (safetensors file)
- ✅ Initializes connector layers randomly
- ✅ Starts from step 0

### Resume Logic Flow

The training script follows this decision tree:

```
1. Check finetune_from_hf
   ├─ True:  Load configs from model_path/{llm,vit}_config.json
   └─ False: Load configs from llm_path, vit_path (HuggingFace transformers)

2. Check auto_resume
   ├─ True:  Look for latest checkpoint in checkpoint_dir
   │         ├─ Found:     resume_from = latest_ckpt, resume_model_only = False
   │         └─ Not found: Use resume_from arg, resume_model_only arg
   └─ False: Use resume_from arg, resume_model_only arg

3. Load checkpoint (if resume_from is set)
   ├─ Detect format (HuggingFace vs Sharded)
   ├─ Load model weights (before or after FSDP wrapping)
   └─ Load optimizer/scheduler (only if resume_model_only=False)

4. Initialize training state
   ├─ resume_model_only=True:  train_step = 0
   └─ resume_model_only=False: train_step = loaded_step
```

### Important Notes

- **`max_latent_size` must match checkpoint:** When finetuning BAGEL, always set `max_latent_size=64` to match pretrained weights. Mismatch causes out-of-bounds errors.
- **HuggingFace format is read-only for components:** When `finetune_from_hf=True`, the script creates model structure from configs but doesn't load component weights from `llm_path`/`vit_path`. All weights come from `resume_from`.
- **EMA weights vs regular weights:** EMA weights are typically used for inference/evaluation. For continued training, regular weights (`finetune_from_ema=False`) are recommended.
- **Sharded checkpoints save memory:** During training, checkpoints are saved in FSDP sharded format by default (`use_sharded_checkpoint=True`) to prevent OOM errors.

**Distributed‑launch environment variables**

| Var                           | Meaning                           |
| ----------------------------- | --------------------------------- |
| `num_nodes` / `node_rank`     | Multi‑node orchestration indices. |
| `nproc_per_node`              | Number of GPUs per node.          |
| `master_addr` / `master_port` | NCCL rendezvous endpoint.         |


## Logging config


| Argument         | Default               | Description                                          |
| ---------------- | --------------------- | ---------------------------------------------------- |
| `results_dir`    | `results`             | Root directory for logs and metrics.                 |
| `checkpoint_dir` | `results/checkpoints` | Checkpoints are saved here.                          |
| `log_every`      | `10`                  | Steps between console / W\&B logs.                   |
| `wandb_project`  | `bagel`               | Weights & Biases project name.                       |
| `wandb_name`     | `run`                 | Run name inside the project.                         |
| `wandb_offline`  | `False`               | Switch to offline mode (logs locally, sync later).   |
| `wandb_resume`   | `allow`               | Resumption policy if an existing run ID is detected. |

> **Tip**  Export `WANDB_API_KEY` before launching if you want online dashboards.

---

## Troubleshooting

If you encounter errors during training setup or execution, see the [**Troubleshooting Guide**](./TROUBLESHOOTING.md) for common issues and solutions.
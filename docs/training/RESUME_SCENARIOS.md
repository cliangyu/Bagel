# BAGEL Training Resume Scenarios

This guide explains the two main training scenarios and the correct arguments for each.

## Understanding Checkpoint Types

| Checkpoint Type | Contains | Source |
|----------------|----------|--------|
| **Official BAGEL** | Only EMA weights (`ema.safetensors`) | HuggingFace release (BAGEL-7B-MoT) |
| **Our Training Checkpoints** | Both model (`model/`) and EMA weights | Saved during training with `use_sharded_checkpoint=True` |

## Scenario 1: Finetune from Official BAGEL-7B-MoT

**Goal:** Start fresh training from pretrained BAGEL model at step 0.

### Required Arguments

```bash
--finetune_from_hf True          # Load model structure from model_path configs
--model_path /path/to/BAGEL-7B-MoT
--resume_from /path/to/BAGEL-7B-MoT  # Load weights from here
--resume_model_only True         # Only load weights, reset training state
--finetune_from_ema True         # ⚠️  CRITICAL: Official BAGEL only has EMA weights
--auto_resume False              # Don't search for checkpoints
```

### Logic Flow

1. **Config Loading** (`finetune_from_hf=True`):
   ```python
   # Lines 466-468
   llm_config = Qwen2Config.from_json_file(
       os.path.join(model_path, "llm_config.json")
   )
   # Similar for vit_config from vit_config.json
   # VAE loaded from model_path/ae.safetensors
   ```

2. **Model Creation** (`finetune_from_hf=True`):
   ```python
   # Line 477: Create model from config (random initialization)
   language_model = Qwen2ForCausalLM(llm_config).to(torch.bfloat16)
   ```

3. **Resume Logic** (`auto_resume=False`):
   ```python
   # Lines 453-459: Use explicit resume_from
   resume_from = training_args.resume_from  # = model_path
   resume_model_only = training_args.resume_model_only  # = True
   finetune_from_ema = training_args.finetune_from_ema  # = True (if resume_model_only=True)
   ```

4. **Weight Loading** (`finetune_from_ema=True`):
   ```python
   # Lines 156-160 in fsdp_utils.py
   if resume_from_ema:
       model_state_dict_path = os.path.join(resume_from, "ema.safetensors")
   else:
       model_state_dict_path = os.path.join(resume_from, "model.safetensors")
   model_state_dict = load_file(model_state_dict_path, device="cpu")
   ```

5. **Training State** (`resume_model_only=True`):
   ```python
   # Lines 644-647: Reset to step 0
   if resume_model_only:
       train_step = 0
       data_status = None
   ```

### Why finetune_from_ema=True is Required

Official BAGEL-7B-MoT only contains `ema.safetensors`:
```bash
$ ls /path/to/BAGEL-7B-MoT/*.safetensors
ae.safetensors        # VAE weights
ema.safetensors       # Model weights (EMA only!)
# NO model.safetensors file exists!
```

If you set `finetune_from_ema=False`, the code will look for `model.safetensors` which doesn't exist, causing:
```
FileNotFoundError: No such file or directory: ".../BAGEL-7B-MoT/model.safetensors"
```

---

## Scenario 2: Resume from Our Finetuned Checkpoint

**Goal:** Continue training from where we left off.

### Scenario 2A: Auto-Resume (Recommended)

**Use case:** Resume training after interruption, SLURM timeout, or manual stop.

```bash
--finetune_from_hf True          # Still True (model structure from original model_path)
--model_path /path/to/BAGEL-7B-MoT  # Original pretrained model path (for configs)
--checkpoint_dir /path/to/checkpoints  # Where we save checkpoints during training
--auto_resume True               # ⚠️ KEY: Automatically find latest checkpoint
```

### Logic Flow

1. **Auto-Resume Logic** (`auto_resume=True`):
   ```python
   # Lines 441-452
   if training_args.auto_resume:
       resume_from = get_latest_ckpt(training_args.checkpoint_dir)
       if resume_from is None:
           # No checkpoint found, fall back to resume_from argument
           resume_from = training_args.resume_from
           resume_model_only = training_args.resume_model_only
       else:
           # Found checkpoint! Force full resume
           resume_model_only = False  # ⚠️ Overridden to False
           finetune_from_ema = False  # ⚠️ Overridden to False
   ```

2. **Checkpoint Loading** (Sharded format):
   ```python
   # Lines 593-607: Load from sharded checkpoint after FSDP wrapping
   # Loads model weights from model/ directory
   ```

3. **Optimizer/Scheduler Loading** (`resume_model_only=False`):
   ```python
   # Lines 648-662: Load full training state
   _, _, optimizer, scheduler, train_step, data_status = (
       ShardedCheckpointManager.load_sharded_checkpoint(...)
   )
   # Continues from previous train_step (e.g., 10000)
   ```

### Important Notes

- When `auto_resume=True` finds a checkpoint, it **ignores** your `resume_model_only` and `finetune_from_ema` settings
- It always sets `resume_model_only=False` and `finetune_from_ema=False`
- This is intentional: you want to resume everything (model + optimizer + step), not start fresh

### Scenario 2B: Finetune from Our Checkpoint

**Use case:** Take a checkpoint from previous training and start fresh training at step 0.

```bash
--finetune_from_hf True
--model_path /path/to/BAGEL-7B-MoT  # For configs
--resume_from /path/to/our/checkpoint/0000010000  # Our saved checkpoint
--resume_model_only True         # Reset to step 0
--finetune_from_ema False        # ⚠️ Use regular weights, not EMA
--auto_resume False
```

**Why `finetune_from_ema=False`?**
Our checkpoints contain both `model/` (regular weights) and EMA weights. For continued training, regular weights are better than EMA weights. EMA weights are optimized for inference, not training.

---

## Comparison Table

| Scenario | `finetune_from_hf` | `resume_from` | `resume_model_only` | `finetune_from_ema` | `auto_resume` | Result |
|----------|-------------------|---------------|---------------------|---------------------|---------------|--------|
| **Finetune from Official BAGEL** | `True` | `model_path` | `True` | `True` ⚠️ | `False` | Load EMA weights, start at step 0 |
| **Resume Training (Auto)** | `True` | N/A | N/A | N/A | `True` | Load everything, continue from last step |
| **Resume Training (Manual)** | `True` | `checkpoint_path` | `False` | `False` | `False` | Load everything, continue from checkpoint step |
| **Finetune from Our Checkpoint** | `True` | `checkpoint_path` | `True` | `False` | `False` | Load model weights, start at step 0 |

---

## Complete Examples

### Example 1: Finetune from BAGEL-7B-MoT

```bash
#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

model_path="/path/to/BAGEL-7B-MoT"
output_path="/path/to/output/run_$(date +%Y%m%d_%H%M%S)"
ckpt_path="${output_path}/checkpoints"

mkdir -p ${output_path} ${ckpt_path}

torchrun \
  --nnodes=1 \
  --nproc_per_node=8 \
  --master_addr=localhost \
  --master_port=29500 \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/example.yaml \
  --layer_module Qwen2MoTDecoderLayer \
  --model_path ${model_path} \
  --llm_path hf/Qwen2.5-0.5B-Instruct \
  --vae_path flux/vae/ae.safetensors \
  --vit_path hf/siglip-so400m-14-980-flash-attn2-navit \
  --use_flex True \
  --finetune_from_hf True \
  --resume_from ${model_path} \
  --resume_model_only True \
  --finetune_from_ema True \
  --results_dir ${output_path} \
  --checkpoint_dir ${ckpt_path} \
  --max_latent_size 64 \
  --num_workers 1 \
  --num_shard 8 \
  --visual_gen True \
  --visual_und True \
  --save_every 2000 \
  --log_every 10 \
  --wandb_project bagel_finetune \
  --lr 2e-5 \
  --total_steps 100000 \
  --warmup_steps 2000
```

### Example 2: Resume Training (Auto)

```bash
#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

model_path="/path/to/BAGEL-7B-MoT"
checkpoint_dir="/path/to/output/previous_run/checkpoints"

torchrun \
  --nnodes=1 \
  --nproc_per_node=8 \
  --master_addr=localhost \
  --master_port=29500 \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/example.yaml \
  --layer_module Qwen2MoTDecoderLayer \
  --model_path ${model_path} \
  --llm_path hf/Qwen2.5-0.5B-Instruct \
  --vae_path flux/vae/ae.safetensors \
  --vit_path hf/siglip-so400m-14-980-flash-attn2-navit \
  --use_flex True \
  --finetune_from_hf True \
  --checkpoint_dir ${checkpoint_dir} \
  --auto_resume True \
  --results_dir ${checkpoint_dir}/.. \
  --max_latent_size 64 \
  --num_workers 1 \
  --num_shard 8 \
  --visual_gen True \
  --visual_und True \
  --save_every 2000 \
  --log_every 10 \
  --wandb_project bagel_finetune \
  --lr 2e-5 \
  --total_steps 100000 \
  --warmup_steps 2000
```

---

## Common Mistakes

### ❌ Mistake 1: Wrong finetune_from_ema for Official BAGEL

```bash
# WRONG: Will crash with FileNotFoundError
--resume_from /path/to/BAGEL-7B-MoT \
--finetune_from_ema False  # ❌ Official BAGEL has no model.safetensors!
```

```bash
# CORRECT:
--resume_from /path/to/BAGEL-7B-MoT \
--finetune_from_ema True  # ✅ Load from ema.safetensors
```

### ❌ Mistake 2: Using auto_resume for fresh finetuning

```bash
# WRONG: Will search for checkpoints in checkpoint_dir
--auto_resume True \
--resume_from /path/to/BAGEL-7B-MoT  # ❌ resume_from ignored if checkpoint found!
```

```bash
# CORRECT:
--auto_resume False \
--resume_from /path/to/BAGEL-7B-MoT  # ✅ Explicitly use this path
```

### ❌ Mistake 3: Forgetting to set resume_model_only

```bash
# WRONG: Tries to load optimizer/scheduler from BAGEL (will fail)
--resume_from /path/to/BAGEL-7B-MoT \
--resume_model_only False  # ❌ BAGEL has no optimizer states!
```

```bash
# CORRECT:
--resume_from /path/to/BAGEL-7B-MoT \
--resume_model_only True  # ✅ Only load weights
```

---

## Debugging Checklist

If training fails to start, check:

1. **File existence:**
   ```bash
   # For official BAGEL
   ls /path/to/BAGEL-7B-MoT/ema.safetensors  # Must exist
   ls /path/to/BAGEL-7B-MoT/llm_config.json  # Must exist
   ls /path/to/BAGEL-7B-MoT/vit_config.json  # Must exist
   ls /path/to/BAGEL-7B-MoT/ae.safetensors   # Must exist

   # For our checkpoints
   ls /path/to/checkpoint/0000010000/model/  # Must exist (directory)
   ```

2. **Argument combination:**
   - `finetune_from_hf=True` required when loading from BAGEL or our checkpoints
   - `finetune_from_ema=True` only for official BAGEL (has only EMA)
   - `resume_model_only=True` when starting fresh at step 0
   - `auto_resume=True` only when continuing previous run

3. **max_latent_size:**
   ```bash
   --max_latent_size 64  # Must match pretrained model (BAGEL-7B uses 64)
   ```

---

## References

- Training script: `train/pretrain_unified_navit.py` lines 440-677
- Checkpoint loading: `train/fsdp_utils.py` lines 152-184
- Sharded checkpoint manager: `train/fsdp_checkpoint_manager.py`

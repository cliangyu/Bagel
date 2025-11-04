#!/usr/bin/env python3
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""
Improved Auto Interleaved Inference with Proper Dual CFG
Based on the implementation from Interleaving-Reasoning-Generation/eval/multi_turn/tiif/tiif_multi_turn_gen.py
Implements proper 3-context dual CFG strategy for multi-turn generation
"""

import os
import sys
import argparse
import copy
from typing import List, Dict, Union
from PIL import Image
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modeling.bagel.qwen2_navit import NaiveCache
from data.transforms import ImageTransform
from scripts.interleaved_inference_script import load_model, setup_gpu_devices, set_seed

# System prompt for thinking + generation
GEN_THINK_SYSTEM_PROMPT = """You should first think about the planning process in the mind and then generate the image.
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here.
After generating an image and completing one round of thinking, you should continue to analyze and think further, then generate another improved image. For each subsequent round, carefully compare the previously generated image with the new one, identify specific visual differences and improvements, and generate a detailed "think process" that explains how to transform the previous image into the improved version.
The think process for each improvement round must follow this structure:
1. Start with <think> and end with </think>
2. Have clear paragraph breaks with the following sections:
   - Initial analysis paragraph (acknowledge shortcomings of the previous image)
   - ### Detailed Explanation of Required Improvements:
   - ### Step-by-Step Modification Guidance:
   - ### Final Comprehensive Prompt for the Improved Image:
Each section should provide concrete, actionable guidance for text-to-image generation, focusing on composition, lighting, colors, textures, positioning, and style. Do not mention the improved image directly; only provide the think process. Repeat this process for each new image, ensuring each think process is specific enough to guide precise image improvements.
"""


def move_generation_input_to_device(generation_input, device):
    """Move all tensors in generation_input to device with consistent dtype"""
    for k, v in generation_input.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                generation_input[k] = v.to(device=device, dtype=torch.bfloat16)
            else:
                generation_input[k] = v.to(device=device)
    return generation_input


class ImprovedAutoInterleaveInferencer:
    """
    Auto-interleaved inferencer with proper dual CFG implementation

    Key features:
    - Turn 1: Single CFG (text conditioning vs unconditional)
    - Turn 2+: Dual CFG (text + image conditioning)
    - Proper 3-context KV cache management
    - Previous images encoded with both VAE and ViT
    """

    def __init__(
        self,
        model,
        vae_model,
        tokenizer,
        new_token_ids,
        device="cuda:0",
        resolution=1024,
    ):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.new_token_ids = new_token_ids
        self.device = device
        self.resolution = resolution

        # Initialize transforms
        self.vae_transform = ImageTransform(1024, 512, 16)
        self.vit_transform = ImageTransform(980, 224, 14)

        # Generation history
        self.images = []
        self.thoughts = []
        self.original_prompt = None

    def generate_turn_1(
        self,
        prompt: str,
        num_timesteps: int = 50,
        cfg_text_scale: float = 4.0,
        cfg_interval: List[float] = [0.4, 1.0],
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        timestep_shift: float = 3.0,
        max_think_tokens: int = 1000,
        text_temperature: float = 0.3,
    ) -> Dict[str, Union[str, Image.Image]]:
        """
        Generate Turn 1: Think1 → Image1

        Context structure:
        - Main: System → User Prompt → Think1 → Image1
        - CFG: System only → Image1
        """
        h, w = self.resolution, self.resolution

        # Store original prompt for later use
        self.original_prompt = prompt

        with torch.no_grad():
            # Initialize KV cache
            past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
            newlens = [0]
            new_rope = [0]

            # Add system prompt to main context
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[GEN_THINK_SYSTEM_PROMPT],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )

            # Freeze CFG context (only has system prompt)
            cfg_text_past_key_values = copy.deepcopy(past_key_values)

            # Prepare CFG generation input
            cfg_generation_input = self.model.prepare_vae_latent_cfg(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                image_sizes=[(h, w)],
            )
            cfg_generation_input = move_generation_input_to_device(cfg_generation_input, self.device)

            # Add user prompt to main context (NOT to CFG context)
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[prompt],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )

            # Generate Think1
            print("[Turn 1] Generating thinking text...")
            tmp_past_key_values = copy.deepcopy(past_key_values)
            tmp_newlens = copy.deepcopy(newlens)
            tmp_new_rope = copy.deepcopy(new_rope)

            tmp_generation_input = self.model.prepare_start_tokens(
                tmp_newlens, tmp_new_rope, self.new_token_ids
            )
            tmp_generation_input = move_generation_input_to_device(tmp_generation_input, self.device)

            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                unpacked_latent = self.model.generate_text(
                    past_key_values=tmp_past_key_values,
                    max_length=max_think_tokens,
                    do_sample=True,
                    temperature=text_temperature,
                    end_token_id=self.new_token_ids["eos_token_id"],
                    **tmp_generation_input,
                )

            output = self.tokenizer.decode(unpacked_latent[:, 0])
            think1 = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
            print(f"[Turn 1] Thinking: {think1[:200]}...")

            # Add Think1 to main context
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[think1],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )

            # Generate Image1 with CFG
            print("[Turn 1] Generating image...")
            generation_input = self.model.prepare_vae_latent(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                image_sizes=[(h, w)],
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)

            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                unpacked_latent = self.model.generate_image(
                    past_key_values=past_key_values,
                    num_timesteps=num_timesteps,
                    cfg_text_scale=cfg_text_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                    cfg_text_past_key_values=cfg_text_past_key_values,
                    cfg_text_packed_position_ids=cfg_generation_input["cfg_packed_position_ids"],
                    cfg_text_key_values_lens=cfg_generation_input["cfg_key_values_lens"],
                    cfg_text_packed_query_indexes=cfg_generation_input["cfg_packed_query_indexes"],
                    cfg_text_packed_key_value_indexes=cfg_generation_input["cfg_packed_key_value_indexes"],
                    **generation_input,
                )

            # Decode latent to image
            latent = unpacked_latent[0]
            latent = latent.reshape(1, h // 16, w // 16, 2, 2, 16)
            latent = torch.einsum("nhwpqc->nchpwq", latent)
            latent = latent.reshape(1, 16, h // 8, w // 8)
            latent = latent.to(device=self.device, dtype=torch.bfloat16)

            image_tensor = self.vae_model.decode(latent)
            image = (
                ((image_tensor * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            image1 = Image.fromarray(image)
            print("[Turn 1] Image generated!")

            # Store results
            self.images.append(image1)
            self.thoughts.append(think1)

            # Return context for next turn
            return {
                "past_key_values": past_key_values,
                "newlens": newlens,
                "new_rope": new_rope,
                "image": image1,
                "text": think1,
            }

    def generate_turn_n(
        self,
        turn_num: int,
        prev_context: Dict,
        num_timesteps: int = 50,
        cfg_text_scale: float = 4.0,
        cfg_img_scale: float = 2.0,
        cfg_interval: List[float] = [0.0, 1.0],
        cfg_renorm_min: float = 0.0,
        cfg_type: str = "serial_text_img",
        cfg_renorm_type: str = "text_channel",
        timestep_shift: float = 3.0,
        max_think_tokens: int = 1000,
        text_temperature: float = 0.3,
    ) -> Dict[str, Union[str, Image.Image]]:
        """
        Generate Turn N (N >= 2): ThinkN → ImageN

        Context structure:
        - Main: ... → Image(N-1) [VAE+ViT] → ThinkN → ImageN
        - CFG Text: ... → Image(N-1) [VAE+ViT] → ImageN (no ThinkN)
        - CFG Img: System → User → Think1 → ... → ThinkN → ImageN (no images)
        """
        h, w = self.resolution, self.resolution
        prev_image = prev_context["image"]
        past_key_values = prev_context["past_key_values"]
        newlens = prev_context["newlens"]
        new_rope = prev_context["new_rope"]

        with torch.no_grad():
            # Add Image(N-1) to main context via dual encoding
            print(f"[Turn {turn_num}] Adding previous image to context (VAE + ViT)...")

            # VAE encoding
            generation_input_vae, newlens, new_rope = self.model.prepare_vae_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[prev_image],
                transforms=self.vae_transform,
                new_token_ids=self.new_token_ids,
            )
            generation_input_vae = move_generation_input_to_device(generation_input_vae, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vae(
                    self.vae_model, past_key_values, **generation_input_vae
                )

            # ViT encoding
            generation_input_vit, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[prev_image],
                transforms=self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            generation_input_vit = move_generation_input_to_device(generation_input_vit, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vit(
                    past_key_values, **generation_input_vit
                )

            # Freeze CFG text context (has image, will NOT have ThinkN)
            cfg_text_past_key_values = copy.deepcopy(past_key_values)

            # Update CFG generation input for turn N
            cfg_generation_input_turn_n = self.model.prepare_vae_latent_cfg(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                image_sizes=[(h, w)],
            )
            cfg_generation_input_turn_n = move_generation_input_to_device(
                cfg_generation_input_turn_n, self.device
            )

            # Build CFG img context from scratch (text-only, no images)
            print(f"[Turn {turn_num}] Building CFG img context (text-only)...")
            cfg_img_past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
            cfg_img_newlens = [0]
            cfg_img_new_rope = [0]

            # Add system prompt
            cfg_img_input, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
                curr_kvlens=cfg_img_newlens,
                curr_rope=cfg_img_new_rope,
                prompts=[GEN_THINK_SYSTEM_PROMPT],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            cfg_img_input = move_generation_input_to_device(cfg_img_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                cfg_img_past_key_values = self.model.forward_cache_update_text(
                    cfg_img_past_key_values, **cfg_img_input
                )

            # Add original user prompt to cfg_img context
            cfg_img_input, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
                curr_kvlens=cfg_img_newlens,
                curr_rope=cfg_img_new_rope,
                prompts=[self.original_prompt],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            cfg_img_input = move_generation_input_to_device(cfg_img_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                cfg_img_past_key_values = self.model.forward_cache_update_text(
                    cfg_img_past_key_values, **cfg_img_input
                )

            # Add all thinking texts to cfg_img context (no images!)
            for i, thought in enumerate(self.thoughts):
                cfg_img_input, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
                    curr_kvlens=cfg_img_newlens,
                    curr_rope=cfg_img_new_rope,
                    prompts=[thought],
                    tokenizer=self.tokenizer,
                    new_token_ids=self.new_token_ids,
                )
                cfg_img_input = move_generation_input_to_device(cfg_img_input, self.device)
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    cfg_img_past_key_values = self.model.forward_cache_update_text(
                        cfg_img_past_key_values, **cfg_img_input
                    )

            # Generate ThinkN
            print(f"[Turn {turn_num}] Generating thinking text...")
            tmp_past_key_values = copy.deepcopy(past_key_values)
            tmp_newlens = copy.deepcopy(newlens)
            tmp_new_rope = copy.deepcopy(new_rope)

            tmp_generation_input = self.model.prepare_start_tokens(
                tmp_newlens, tmp_new_rope, self.new_token_ids
            )
            tmp_generation_input = move_generation_input_to_device(tmp_generation_input, self.device)

            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                unpacked_latent = self.model.generate_text(
                    past_key_values=tmp_past_key_values,
                    max_length=max_think_tokens,
                    do_sample=True,
                    temperature=text_temperature,
                    end_token_id=self.new_token_ids["eos_token_id"],
                    **tmp_generation_input,
                )

            output = self.tokenizer.decode(unpacked_latent[:, 0])
            think_n = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
            print(f"[Turn {turn_num}] Thinking: {think_n[:200]}...")

            # Add ThinkN to main context
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[think_n],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )

            # Add ThinkN to cfg_img context
            cfg_img_input, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
                curr_kvlens=cfg_img_newlens,
                curr_rope=cfg_img_new_rope,
                prompts=[think_n],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            cfg_img_input = move_generation_input_to_device(cfg_img_input, self.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                cfg_img_past_key_values = self.model.forward_cache_update_text(
                    cfg_img_past_key_values, **cfg_img_input
                )

            # Prepare cfg_img generation input
            cfg_img_generation_input_turn_n = self.model.prepare_vae_latent_cfg(
                curr_kvlens=cfg_img_newlens,
                curr_rope=cfg_img_new_rope,
                image_sizes=[(h, w)],
            )
            cfg_img_generation_input_turn_n = move_generation_input_to_device(
                cfg_img_generation_input_turn_n, self.device
            )

            # Generate ImageN with dual CFG
            print(f"[Turn {turn_num}] Generating image with dual CFG...")
            generation_input = self.model.prepare_vae_latent(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                image_sizes=[(h, w)],
                new_token_ids=self.new_token_ids,
            )
            generation_input = move_generation_input_to_device(generation_input, self.device)

            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                unpacked_latent = self.model.generate_image(
                    past_key_values=past_key_values,
                    num_timesteps=num_timesteps,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_type=cfg_type,
                    cfg_renorm_type=cfg_renorm_type,
                    cfg_text_past_key_values=cfg_text_past_key_values,
                    cfg_img_past_key_values=cfg_img_past_key_values,
                    cfg_text_packed_position_ids=cfg_generation_input_turn_n["cfg_packed_position_ids"],
                    cfg_text_key_values_lens=cfg_generation_input_turn_n["cfg_key_values_lens"],
                    cfg_text_packed_query_indexes=cfg_generation_input_turn_n["cfg_packed_query_indexes"],
                    cfg_text_packed_key_value_indexes=cfg_generation_input_turn_n["cfg_packed_key_value_indexes"],
                    cfg_img_packed_position_ids=cfg_img_generation_input_turn_n["cfg_packed_position_ids"],
                    cfg_img_key_values_lens=cfg_img_generation_input_turn_n["cfg_key_values_lens"],
                    cfg_img_packed_query_indexes=cfg_img_generation_input_turn_n["cfg_packed_query_indexes"],
                    cfg_img_packed_key_value_indexes=cfg_img_generation_input_turn_n["cfg_packed_key_value_indexes"],
                    **generation_input,
                )

            # Decode latent to image
            latent = unpacked_latent[0]
            latent = latent.reshape(1, h // 16, w // 16, 2, 2, 16)
            latent = torch.einsum("nhwpqc->nchpwq", latent)
            latent = latent.reshape(1, 16, h // 8, w // 8)
            latent = latent.to(device=self.device, dtype=torch.bfloat16)

            image_tensor = self.vae_model.decode(latent)
            image = (
                ((image_tensor * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            image_n = Image.fromarray(image)
            print(f"[Turn {turn_num}] Image generated!")

            # Store results
            self.images.append(image_n)
            self.thoughts.append(think_n)

            # Return context for next turn
            return {
                "past_key_values": past_key_values,
                "newlens": newlens,
                "new_rope": new_rope,
                "image": image_n,
                "text": think_n,
            }

    def generate_multi_turn(
        self,
        prompt: str,
        num_turns: int = 2,
        **kwargs
    ) -> List[Dict[str, Union[str, Image.Image]]]:
        """
        Generate multi-turn thinking + images

        Args:
            prompt: Initial user prompt
            num_turns: Number of turns (images) to generate
            **kwargs: Generation parameters

        Returns:
            List of results for each turn
        """
        results = []

        # Turn 1
        print(f"\n{'='*70}")
        print(f"Starting Turn 1")
        print(f"{'='*70}\n")

        turn1_result = self.generate_turn_1(prompt, **kwargs)
        results.append({
            "turn": 1,
            "text": turn1_result["text"],
            "image": turn1_result["image"],
        })

        # Turn 2+
        prev_context = turn1_result
        for turn in range(2, num_turns + 1):
            print(f"\n{'='*70}")
            print(f"Starting Turn {turn}")
            print(f"{'='*70}\n")

            turn_n_result = self.generate_turn_n(turn, prev_context, **kwargs)
            results.append({
                "turn": turn,
                "text": turn_n_result["text"],
                "image": turn_n_result["image"],
            })
            prev_context = turn_n_result

        return results


def save_results_to_markdown(results: List[Dict], prompt: str, output_file: str):
    """Save generation results to markdown file for visualization"""

    md_content = f"""# Auto-Interleaved Multi-Turn Generation Results

## Initial Prompt
{prompt}

## Generation Results

"""

    for result in results:
        turn = result["turn"]
        text = result["text"]
        image = result["image"]

        # Save image
        image_filename = f"turn_{turn}_image.png"
        image.save(image_filename)

        md_content += f"""### Turn {turn}

**Thinking Process:**
```
{text}
```

**Generated Image:**
![Turn {turn} Image]({image_filename})

---

"""

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Improved Auto Interleaved Inference with Dual CFG"
    )
    parser.add_argument("--model_path", type=str,
                        default="/opt/hpcaas/.mounts/fs-06ad2f76a5ad0b18f/leonlc/models/BAGEL-7B-MoT",
                        help="Path to BAGEL model")
    parser.add_argument("--prompt", type=str, required=True,
                        help="Initial prompt for generation")
    parser.add_argument("--num_turns", type=int, default=3,
                        help="Number of turns to generate")
    parser.add_argument("--output_md", type=str, default="multi_turn_results.md",
                        help="Output markdown file")
    parser.add_argument("--resolution", type=int, default=1024,
                        help="Image resolution")
    parser.add_argument("--num_timesteps", type=int, default=50,
                        help="Number of diffusion timesteps")
    parser.add_argument("--gpu_ids", type=str, default="2",
                        help="GPU IDs to use")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Setup
    set_seed(args.seed)
    setup_gpu_devices(args.gpu_ids)
    device = f"cuda:{args.gpu_ids.split(',')[0]}"

    # Load model
    print("Loading BAGEL model...")
    model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids = load_model(
        args.model_path
    )

    # Initialize inferencer
    inferencer = ImprovedAutoInterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
        device=device,
        resolution=args.resolution,
    )

    # Generate multi-turn
    print(f"\n{'='*70}")
    print(f"Prompt: {args.prompt}")
    print(f"Number of turns: {args.num_turns}")
    print(f"{'='*70}\n")

    results = inferencer.generate_multi_turn(
        prompt=args.prompt,
        num_turns=args.num_turns,
        num_timesteps=args.num_timesteps,
        # Turn 1 CFG parameters
        cfg_text_scale=4.0,
        cfg_interval=[0.4, 1.0],
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        timestep_shift=3.0,
        max_think_tokens=1000,
        text_temperature=0.3,
    )

    # Save results to markdown
    save_results_to_markdown(results, args.prompt, args.output_md)

    print("\n✓ Generation complete!")


if __name__ == "__main__":
    main()

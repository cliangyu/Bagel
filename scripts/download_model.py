#!/usr/bin/env python3
"""
Download BAGEL-7B-MoT model from HuggingFace
"""

import os
import argparse
from huggingface_hub import snapshot_download

def download_model(repo_id="ByteDance-Seed/BAGEL-7B-MoT", local_dir="models/BAGEL-7B-MoT"):
    """Download BAGEL model from HuggingFace"""

    print(f"Downloading {repo_id} to {local_dir}...")
    print("This may take a while depending on your internet connection...")

    # Create directory if it doesn't exist
    os.makedirs(local_dir, exist_ok=True)

    # Download the model
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    print(f"\n✓ Model downloaded successfully to: {local_dir}")
    print("\nYou can now run inference with:")
    print(f"  python scripts/improved_auto_interleave.py --model_path {local_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download BAGEL-7B-MoT model")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="ByteDance-Seed/BAGEL-7B-MoT",
        help="HuggingFace repository ID"
    )
    parser.add_argument(
        "--local_dir",
        type=str,
        default="models/BAGEL-7B-MoT",
        help="Local directory to save the model"
    )

    args = parser.parse_args()
    download_model(args.repo_id, args.local_dir)

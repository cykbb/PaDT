#!/usr/bin/env python3
"""
Download preprocessed PaDT datasets from HuggingFace.
This script downloads the official preprocessed datasets, saving you from
manual downloading and preprocessing of raw COCO/RefCOCO data.
"""

import os
from huggingface_hub import snapshot_download

# Create dataset directory
dataset_dir = "./dataset_hf"
os.makedirs(dataset_dir, exist_ok=True)

datasets = {
    "COCO": "PaDT-MLLM/COCO",
    "RefCOCO": "PaDT-MLLM/RefCOCO", 
    "ReferringImageCaptioning": "PaDT-MLLM/ReferringImageCaptioning"
}

print("=" * 60)
print("Downloading PaDT preprocessed datasets from HuggingFace")
print("=" * 60)

for name, repo_id in datasets.items():
    print(f"\n📦 Downloading {name} from {repo_id}...")
    local_dir = os.path.join(dataset_dir, name)
    
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            resume_download=True,
        )
        print(f"✅ {name} downloaded successfully to {local_dir}")
    except Exception as e:
        print(f"❌ Error downloading {name}: {e}")
        print(f"   You can manually download from: https://huggingface.co/datasets/{repo_id}")

print("\n" + "=" * 60)
print("Download complete!")
print("=" * 60)
print("\nDatasets saved to:", os.path.abspath(dataset_dir))
print("\nNext steps:")
print("1. Update data_paths in run_scripts/*.sh to point to downloaded JSON files")
print("2. Example paths:")
for name in datasets.keys():
    print(f"   - {dataset_dir}/{name}/*.json")
print("\n3. Run training: bash run_scripts/padt_ric_3b_sft.sh")

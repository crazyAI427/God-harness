"""Upload a harness output to a PRIVATE Hugging Face repo so the evaluator can load it.

Usage: HF_TOKEN=... python3 upload_model.py OUTPUT_DIR HF_USER/REPO_NAME
"""
import os
import sys

from huggingface_hub import HfApi

src, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path=src, repo_id=repo, ignore_patterns=["wandb_logs/*"])
print(f"uploaded {src} -> {repo}")

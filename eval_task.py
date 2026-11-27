"""Score models on a saved task with the validator's own evaluator, and place them on the real leaderboard.

Run from a G.O.D checkout (uses its evaluator code + the gradientsio/text-evaluator:basilica image):
  cd G.O.D && HF_TOKEN=... uv run --extra dev python ../god-harness/eval_task.py TASK_ID HF_REPO [HF_REPO ...] [--gpu 0]

Private repos are pre-downloaded into ~/.cache/huggingface/hub, which the eval container mounts.
"""
import argparse
import asyncio
import json
import os

from huggingface_hub import snapshot_download

from core.models.dataset_models import ChatTemplateDatasetType
from core.models.dataset_models import DpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.utility_models import FileFormat
from validator.evaluation.local_evaluation import run_evaluation_docker_text


HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_TYPES = {"InstructTextTask": InstructTextDatasetType, "ChatTask": ChatTemplateDatasetType, "DpoTask": DpoDatasetType}


def place(loss, leaderboard):
    losses = sorted(h["test_loss"] for h in leaderboard if h["test_loss"] is not None)
    rank = 1 + sum(l < loss for l in losses)
    return rank, len(losses) + 1, loss - losses[0]


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("task_id")
    p.add_argument("models", nargs="+")
    p.add_argument("--gpu", type=int, nargs="+", default=[0])
    args = p.parse_args()

    task_dir = os.path.join(HERE, "tasks", args.task_id)
    meta = json.load(open(os.path.join(task_dir, "meta.json")))
    for repo in args.models:
        snapshot_download(repo, token=os.environ.get("HF_TOKEN"))

    results = await run_evaluation_docker_text(
        dataset=os.path.join(task_dir, "test_data.json"),
        models=args.models,
        original_model=meta["eval_model"],
        dataset_type=DATASET_TYPES[meta["task_type"]](**meta["dataset_type"]),
        file_format=FileFormat.JSON,
        gpu_ids=args.gpu,
    )

    out_path = os.path.join(task_dir, "harness_results.jsonl")
    with open(out_path, "a", encoding="utf-8") as f:
        for repo, r in results.results.items():
            if isinstance(r, Exception):
                print(f"{repo}: EVAL FAILED: {r}")
                continue
            rank, field, gap = place(r.eval_loss, meta["leaderboard"])
            print(f"{repo}: test_loss={r.eval_loss:.6f}  -> would rank {rank}/{field}  (+{gap:.5f} vs winner)")
            f.write(json.dumps({"model": repo, "test_loss": r.eval_loss, "rank": rank}) + "\n")
    print(f"appended to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

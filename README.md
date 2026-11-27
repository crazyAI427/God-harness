# god-harness

Retrain saved G.O.D text-tournament tasks with your trainer repo, as the validator's trainer does, and score
them with the validator's evaluator. One loop is: **fetch → train → upload → evaluate**.

## Saved tasks (tournament tourn_21d7f15f1e6bf934, round 1, 2026-10-19)

| task | train model | hours | rows (train/test) | your real result (5CJgoMb6) |
|---|---|---|---|---|
| 7923f3a2 | openbmb/MiniCPM5-1B | 1.0 | 51002 / 1000 | 1.287504, rank 7/13 |
| 4b491d44 | unsloth/Llama-3.2-1B-Instruct | 0.75 | 7911 / 879 | 0.684000, rank 9/13 |
| 01923fed | gradients-io-tournaments/augmented-f44b5eb328d7bc4d (pruned TinyLlama) | 0.75 | 10824 / 1000 | 0.805755, rank 7/13 |

`tasks/<id>/test_data.json` is the held-out scoring set. **Never train on it.**

## GPU machine setup (once)

- Linux, NVIDIA driver, Docker + nvidia-container-toolkit (`docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` works)
- 1x H100 80GB for these ~1B tasks (4-12B tasks need 2x), >= 300 GB free disk, >= 128 GB RAM
- `pip install huggingface_hub`; a Hugging Face **write** token in `HF_TOKEN`
- `git clone https://github.com/rayonlabs/G.O.D.git && cd G.O.D && uv sync --extra dev`
- `docker pull gradientsio/text-evaluator:basilica` (the validator's evaluator image)
- copy this `god-harness/` folder next to `G.O.D/`, and clone your trainer repo

## One run

```bash
cd god-harness
./run_task.sh 4b491d44-5a75-4794-b2cf-b134b5d506fa ~/pub-10191 base-e384129 0
python3 upload_model.py runs/base-e384129/4b491d44-5a75-4794-b2cf-b134b5d506fa/checkpoints/4b491d44-5a75-4794-b2cf-b134b5d506fa/harness-base-e384129-4b491d44 YOUR_HF_USER/harness-base-e384129-4b491d44
cd ../G.O.D && uv run --extra dev python ../god-harness/eval_task.py 4b491d44-5a75-4794-b2cf-b134b5d506fa YOUR_HF_USER/harness-base-e384129-4b491d44
```

- `runs/<tag>/<task>/train.log` has the full trainer log (`SN56_VERBOSE=1` disables quiet_mode): LR search, step time, epochs, best step.
- `runs/<tag>/<task>/run.txt` has start/end/wall time.
- `tasks/<task>/harness_results.jsonl` collects every scored model.

## First check: is the harness faithful?

Retrain the code that actually ran (`e384129`) on all three tasks. Each test_loss should land near the real
result in the table above (roughly +-0.003). If not, fix the harness before trusting any experiment.

## Differences from production (known)

- The model is downloaded with plain `snapshot_download`; production's downloader also sanitizes tokenizer config
  and chat templates. If results drift, compare `cache/models/<hash>` with what the miner saw.
- `--network none` instead of the validator's internal bridge (same effect: no internet).
- The time limit kills the container at exactly hours_to_complete; production waits about the same.
- pub-1019's trainer seeds are fixed (HF default 42), so a rerun mostly measures GPU nondeterminism, not seed noise.

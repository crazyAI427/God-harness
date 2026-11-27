"""Save a G.O.D tournament task locally before its signed data links expire (7 days).

Usage: python fetch_task.py TASK_ID [TASK_ID ...]

Writes tasks/<task_id>/:
  task.json            auditing record (signed URLs stripped)
  train_data.json      what miners trained on (/cache/datasets/<task_id>_train_data.json)
  test_data.json       held-out set the validator scores on — evaluation ONLY, never train on it
  baseline_stats.json  passed to the trainer as BASELINE_STATS_PATH (LR estimate, max_length, PLW, NEFTune)
  meta.json            everything run_task.sh / eval_task.py need
Stdlib only, so it runs anywhere.
"""
import json
import os
import sys
import urllib.request

API = "https://api.gradients.io/auditing/tasks/{}"
HERE = os.path.dirname(os.path.abspath(__file__))

INSTRUCT_FIELDS = ["field_system", "field_instruction", "field_input", "field_output", "format", "no_input_format"]
CHAT_FIELDS = ["chat_template", "chat_column", "chat_role_field", "chat_content_field",
               "chat_user_reference", "chat_assistant_reference"]
DPO_FIELDS = ["field_prompt", "field_system", "field_chosen", "field_rejected",
              "prompt_format", "chosen_format", "rejected_format"]


def get(url, timeout=600):
    req = urllib.request.Request(url, headers={"User-Agent": "god-harness"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def dataset_type(task):
    fields = {"InstructTextTask": INSTRUCT_FIELDS, "ChatTask": CHAT_FIELDS, "DpoTask": DPO_FIELDS}.get(task["task_type"])
    if fields is None:
        raise SystemExit(f"{task['task_type']} is not supported by this harness yet")
    return {k: task.get(k) for k in fields}


def fetch(task_id):
    out = os.path.join(HERE, "tasks", task_id)
    os.makedirs(out, exist_ok=True)
    task = json.loads(get(API.format(task_id)))

    for key, name in (("training_data", "train_data.json"), ("test_data", "test_data.json")):
        path = os.path.join(out, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"  {name}: already saved")
            continue
        if not task.get(key):
            raise SystemExit(f"{task_id}: no {key} link in the auditing record")
        data = get(task[key])
        json.loads(data)  # fail loudly on an expired link (S3 returns an XML error)
        with open(path, "wb") as f:
            f.write(data)
        print(f"  {name}: {len(data) / 1e6:.1f} MB")

    with open(os.path.join(out, "baseline_stats.json"), "w", encoding="utf-8") as f:
        json.dump(task.get("baseline_stats"), f)

    meta = {
        "task_id": task_id,
        "task_type": task["task_type"],
        # Miners train from the model-prep output when there is one (e.g. a pruned copy).
        "train_model": task.get("augmented_model_id") or task["model_id"],
        # The evaluator scores against the original model id.
        "eval_model": task["model_id"],
        "hours_to_complete": task["hours_to_complete"],
        "dataset_type": dataset_type(task),
        "use_kl": bool(task.get("use_kl")),
        "kl_coef": task.get("kl_coef"),
        "leaderboard": sorted(
            [{"hotkey": h["hotkey"], "rank": h["rank"], "test_loss": h["test_loss"]}
             for h in task.get("hotkey_details") or []],
            key=lambda h: h["rank"],
        ),
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    for key in ("training_data", "test_data", "synthetic_data"):
        task.pop(key, None)  # signed URLs: expire anyway, and shouldn't be passed around
    with open(os.path.join(out, "task.json"), "w", encoding="utf-8") as f:
        json.dump(task, f, indent=2)
    print(f"{task_id}: {meta['task_type']} {meta['train_model']} {meta['hours_to_complete']}h -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for tid in sys.argv[1:]:
        fetch(tid)

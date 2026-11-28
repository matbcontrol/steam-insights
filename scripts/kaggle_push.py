"""Upload the topic data as a private Kaggle dataset and run notebooks/lora_topics.ipynb on a T4.

Needs a Kaggle API token in ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token)
and a phone-verified account, which Kaggle requires for GPU and internet in notebooks.

  uv run python scripts/kaggle_push.py push     # dataset + kernel, starts the run
  uv run python scripts/kaggle_push.py status
  uv run python scripts/kaggle_push.py pull     # outputs -> eval/results/
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "kaggle"
DATASET_SLUG = "steam-review-topics"
KERNEL_SLUG = "steam-review-topics-lora"
# the Kaggle CLI runs in its own throwaway environment, so it is not a project dependency
KAGGLE = ["uvx", "--with", "six", "kaggle"]


def kaggle(*args: str) -> str:
    out = subprocess.run([*KAGGLE, *args], capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip())
    if out.returncode:
        sys.exit(out.returncode)
    return out.stdout


def username() -> str:
    token = Path.home() / ".kaggle" / "kaggle.json"
    return json.loads(token.read_text())["username"]


def push() -> None:
    user = username()
    data = WORK / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    shutil.copy(WORK / "topics_train.jsonl", data)
    shutil.copy(ROOT / "eval" / "topics_test.jsonl", data)
    (data / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "Steam review topics",
                "id": f"{user}/{DATASET_SLUG}",
                "licenses": [{"name": "other"}],
            }
        )
    )
    exists = (
        subprocess.run(
            [*KAGGLE, "datasets", "status", f"{user}/{DATASET_SLUG}"], capture_output=True, text=True
        ).returncode
        == 0
    )
    if exists:
        kaggle("datasets", "version", "-p", str(data), "-m", "update", "-q")
    else:
        kaggle("datasets", "create", "-p", str(data), "-q")  # private by default

    kernel = WORK / "kernel"
    kernel.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "notebooks" / "lora_topics.ipynb", kernel)
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{KERNEL_SLUG}",
                "title": "Steam review topics LoRA",
                "code_file": "lora_topics.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
            }
        )
    )
    kaggle("kernels", "push", "-p", str(kernel))


def status() -> None:
    kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG}")


def pull() -> None:
    out = WORK / "output"
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{KERNEL_SLUG}", "-p", str(out))
    res = ROOT / "eval" / "results"
    for name in ("lora_report.json", "lora_test_predictions.json"):
        shutil.copy(out / name, res / name)
    print(f"copied to {res}")


if __name__ == "__main__":
    {"push": push, "status": status, "pull": pull}[sys.argv[1]]()

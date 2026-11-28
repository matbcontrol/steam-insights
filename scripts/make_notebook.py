"""Generate notebooks/lora_topics.ipynb (run on a free Kaggle or Colab T4 GPU)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    (
        "md",
        """# LoRA: Qwen2.5-0.5B as a multi-label topic classifier for Steam reviews

Topics: bugs, balance, monetization, performance, content (a review may have several or none).

* Train: `topics_train.jsonl`, silver labels from the cloud model (`scripts/label_topics.py`).
* Test: `topics_test.jsonl`, labelled by hand, never seen in training.
* Model: `Qwen/Qwen2.5-0.5B` with a classification head, LoRA r=16 on attention and MLP projections,
  BCE loss, fp16 on a T4.

Upload the two files as a Kaggle dataset (or to Colab) and set `DATA_DIR`.""",
    ),
    (
        "code",
        """# Kaggle images ship torch, transformers and scikit-learn; only PEFT may be missing.
!pip -q install peft""",
    ),
    (
        "code",
        """import json, time, numpy as np, torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score, precision_recall_fscore_support

# finds the two files wherever the dataset is mounted (Kaggle) or uploaded (Colab: /content)
DATA_DIR = next(p.parent for root in ('/kaggle/input', '/content') for p in Path(root).rglob('topics_train.jsonl'))
TOPICS = ['bugs', 'balance', 'monetization', 'performance', 'content']
MODEL = 'Qwen/Qwen2.5-0.5B'
MAX_LEN, BATCH, EPOCHS, LR = 256, 16, 3, 2e-4
torch.manual_seed(0)
dev = 'cuda'
print(torch.cuda.get_device_name(0), DATA_DIR)
import transformers, peft
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)""",
    ),
    (
        "code",
        """def load(name):
    rows = [json.loads(l) for l in open(DATA_DIR / name, encoding='utf-8')]
    y = np.array([[int(t in r['topics']) for t in TOPICS] for r in rows], dtype=np.float32)
    return [r['text'] for r in rows], y

train_x, train_y = load('topics_train.jsonl')
test_x, test_y = load('topics_test.jsonl')
print(len(train_x), len(test_x), train_y.mean(0).round(3))""",
    ),
    (
        "code",
        """tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(TOPICS), problem_type='multi_label_classification', torch_dtype=torch.float32)
model.config.pad_token_id = tok.pad_token_id
lora = LoraConfig(task_type='SEQ_CLS', r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
model = get_peft_model(model, lora).to(dev)
model.print_trainable_parameters()

class DS(Dataset):
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]

def collate(b):
    enc = tok([t for t, _ in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
    enc['labels'] = torch.tensor(np.stack([y for _, y in b]))
    return enc

train_dl = DataLoader(DS(train_x, train_y), batch_size=BATCH, shuffle=True, collate_fn=collate)
test_dl = DataLoader(DS(test_x, test_y), batch_size=32, collate_fn=collate)""",
    ),
    (
        "code",
        """opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
steps = EPOCHS * len(train_dl)
sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler('cuda')
t0 = time.time()
for epoch in range(EPOCHS):
    model.train(); total = 0
    for batch in train_dl:
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(**batch).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        total += loss.item()
    print(f'epoch {epoch + 1}: loss {total / len(train_dl):.4f}, {time.time() - t0:.0f}s')
train_minutes = (time.time() - t0) / 60""",
    ),
    (
        "code",
        """@torch.no_grad()
def predict(dl):
    model.eval(); probs = []
    t0 = time.time()
    for batch in dl:
        batch = {k: v.to(dev) for k, v in batch.items() if k != 'labels'}
        with torch.autocast('cuda', dtype=torch.float16):
            probs.append(torch.sigmoid(model(**batch).logits.float()).cpu().numpy())
    return np.concatenate(probs), (time.time() - t0) / len(dl.dataset)

probs, sec_per_review = predict(test_dl)
pred = (probs >= 0.5).astype(int)
p, r, f, _ = precision_recall_fscore_support(test_y, pred, zero_division=0)
report = {
    'model': MODEL + ' + LoRA r16',
    'gpu': torch.cuda.get_device_name(0),
    'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__},
    'n_train': len(train_x), 'n_test': len(test_x),
    'macro_f1': round(float(f1_score(test_y, pred, average='macro', zero_division=0)), 3),
    'micro_f1': round(float(f1_score(test_y, pred, average='micro', zero_division=0)), 3),
    'per_topic_f1': {t: round(float(x), 3) for t, x in zip(TOPICS, f)},
    'train_minutes_t4': round(train_minutes, 1),
    'ms_per_review_t4': round(sec_per_review * 1000, 2),
}
print(json.dumps(report, indent=2))
json.dump(report, open('lora_report.json', 'w'), indent=2)
json.dump([[TOPICS[j] for j in range(len(TOPICS)) if row[j]] for row in pred], open('lora_test_predictions.json', 'w'))
model.save_pretrained('qwen05b-topics-lora')""",
    ),
    (
        "md",
        """Copy `lora_report.json` and `lora_test_predictions.json` back to `eval/results/` and run
`uv run python scripts/eval_topics.py` to put the LoRA model next to the keyword baseline and the cloud model.""",
    ),
]


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
        "cells": [
            {
                "cell_type": "markdown" if kind == "md" else "code",
                "metadata": {},
                "source": src,
                **({"outputs": [], "execution_count": None} if kind == "code" else {}),
            }
            for kind, src in CELLS
        ],
    }
    out = ROOT / "notebooks" / "lora_topics.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

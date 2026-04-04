"""
Train TASTEset NER with a normal PyTorch loop (no Hugging Face Trainer).

How this file maps to your learning steps:
  Step 1 — Model name matches the dataset tokenizer (bert-base-uncased).
  Step 2 — label2id.json / id2label (built in your notebook).
  Step 3 — Dataset + DataLoader + padding (collate_fn).
  Step 4 — Load BERT + classification head, loss, optimizer, train loop.
  Step 5 — Validation F1, then test F1.
  Step 6 — Save best checkpoint to disk; test with predict.py.

We still use small pieces of Hugging Face: load_dataset, AutoTokenizer, AutoModel.
The training math (forward, loss, backward, step) is plain PyTorch.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from seqeval.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Same seed => more repeatable runs (not 100% on GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_label_maps(path: Path):
    """
    Step 2: Load tag names <-> numbers from your notebook export.

    label2id:  "B-FOOD" -> 1
    id2label:  1 -> "B-FOOD"
    """
    with path.open(encoding="utf-8") as f:
        label2id = json.load(f)
    id2label = {int(label2id[name]): name for name in label2id}
    return label2id, id2label


# ---------------------------------------------------------------------------
# Step 3a: One row from Hugging Face -> tensors PyTorch can batch
# ---------------------------------------------------------------------------


class TasteNerDataset(Dataset):
    """
    Each TASTEset row already has:
      input_ids, attention_mask, labels  (aligned for BERT)

    We only convert lists -> torch tensors. No tokenization here.
    """

    def __init__(self, hf_split):
        self.rows = hf_split

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Step 3b: Put many rows in one batch = same length (padding)
# ---------------------------------------------------------------------------


def pad_batch(batch, pad_token_id: int):
    """
    In one batch, sentences have different lengths.
    We pad every sequence to the longest length in that batch.

      input_ids:      pad with tokenizer pad id (usually 0 for BERT)
      attention_mask: pad with 0  (means "ignore this position")
      labels:         pad with -100 (means "do not compute loss here")
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)

    batch_input_ids = []
    batch_mask = []
    batch_labels = []

    for item in batch:
        n = item["input_ids"].shape[0]
        extra = max_len - n

        batch_input_ids.append(
            torch.cat(
                [item["input_ids"], torch.full((extra,), pad_token_id, dtype=torch.long)]
            )
        )
        batch_mask.append(
            torch.cat([item["attention_mask"], torch.zeros(extra, dtype=torch.long)])
        )
        batch_labels.append(
            torch.cat([item["labels"], torch.full((extra,), -100, dtype=torch.long)])
        )

    return {
        "input_ids": torch.stack(batch_input_ids),
        "attention_mask": torch.stack(batch_mask),
        "labels": torch.stack(batch_labels),
    }


def make_loader(hf_split, batch_size, shuffle, pad_token_id):
    """Builds a DataLoader with our padding rule."""
    return DataLoader(
        TasteNerDataset(hf_split),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: pad_batch(b, pad_token_id),
    )


# ---------------------------------------------------------------------------
# Step 5: Measure quality (entity-level F1 with seqeval)
# ---------------------------------------------------------------------------


@torch.no_grad()
def entity_f1(model, data_loader, device, id2label):
    """
    For each sentence, collect true tags and predicted tags (strings),
    then seqeval compares spans (B-/I- scheme), not just single tokens.
    """
    model.eval()
    all_true = []
    all_pred = []

    for batch in data_loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        # Forward: logits shape [batch, seq_len, num_labels]
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits
        pred_ids = logits.argmax(dim=-1)

        labels = batch["labels"]
        for b in range(labels.size(0)):
            true_tags = []
            pred_tags = []
            for j in range(labels.size(1)):
                y = labels[b, j].item()
                if y == -100:
                    continue
                true_tags.append(id2label[y])
                pred_tags.append(id2label[pred_ids[b, j].item()])
            all_true.append(true_tags)
            all_pred.append(pred_tags)

    return float(f1_score(all_true, all_pred))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="bert-base-uncased")
    p.add_argument("--label2id", type=Path, default=Path("label2id.json"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument(
        "--max_train_batches",
        type=int,
        default=0,
        help=">0 = stop each epoch early (quick test).",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("saved_model"),
        help="Folder for checkpoints; best model is saved to output_dir/best.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # CPU or GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Step 2: labels ---
    label2id, id2label = load_label_maps(args.label2id)
    num_labels = len(label2id)

    # Need tokenizer only for pad_token_id (used when padding batches)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pad_token_id = int(tokenizer.pad_token_id or 0)

    # --- Step 3: data ---
    # Official "test" split stays for final score; we carve val from "train" only.
    ds = load_dataset("dmargutierrez/TASTESet")
    parts = ds["train"].train_test_split(
        test_size=args.val_ratio, seed=args.seed, shuffle=True
    )
    train_rows = parts["train"]
    val_rows = parts["test"]  # Hugging Face calls this key "test" (it is our validation set)

    train_loader = make_loader(train_rows, args.batch_size, True, pad_token_id)
    val_loader = make_loader(val_rows, args.batch_size, False, pad_token_id)

    # --- Step 4: model ---
    # BERT body + one linear layer per token -> num_labels classes
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ignore_index=-100 matches our padded label positions
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # --- Step 6: save the best weights (by validation F1) for later testing ---
    best_dir = args.output_dir / "best"
    best_val_f1 = -1.0

    # --- Step 4: training loop ---
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader):
            if args.max_train_batches and step >= args.max_train_batches:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            # Standard training step
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits

            # Flatten to [batch*seq_len, num_labels] and [batch*seq_len]
            # CrossEntropyLoss ignores targets equal to -100
            loss = loss_fn(
                logits.view(-1, num_labels),
                batch["labels"].view(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            loss_sum += loss.item()
            n_batches += 1

        avg_loss = loss_sum / max(n_batches, 1)
        val_score = entity_f1(model, val_loader, device, id2label)
        print(
            f"epoch {epoch + 1}/{args.epochs}  "
            f"train_loss={avg_loss:.4f}  val_entity_f1={val_score:.4f}"
        )

        if val_score > best_val_f1:
            best_val_f1 = val_score
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            shutil.copy2(args.label2id, best_dir / "label2id.json")
            print(f"  saved new best to {best_dir} (val_entity_f1={best_val_f1:.4f})")

    # --- Final: test using the best checkpoint (not the last epoch) ---
    if best_val_f1 < 0:
        print("No checkpoint saved; skipping test (train 0 epochs?).")
        return

    print(f"Loading best model from {best_dir} for test evaluation...")
    model = AutoModelForTokenClassification.from_pretrained(best_dir)
    model.to(device)

    test_loader = make_loader(ds["test"], args.batch_size, False, pad_token_id)
    test_score = entity_f1(model, test_loader, device, id2label)
    print(f"test_entity_f1={test_score:.4f}")


if __name__ == "__main__":
    main()

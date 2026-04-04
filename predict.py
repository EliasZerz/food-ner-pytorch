"""
Load a saved TASTEset NER model and print token-level predictions for custom text.

Train first (saves to saved_model/best by default):
  python train.py

Then run:
  python predict.py --text "2 cups flour and 1 tsp salt"
  python predict.py --model_dir saved_model/best

Web UI:
  pip install gradio
  python ui.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer


def id2label_map(model) -> dict[int, str]:
    """HF config stores id2label keys as strings after load; normalize to int."""
    return {int(k): v for k, v in model.config.id2label.items()}


class NerPredictor:
    """Loads tokenizer + model once; run predict() on arbitrary text."""

    def __init__(self, model_dir: Path, device: torch.device | None = None):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Missing model folder: {self.model_dir}\nTrain first: python train.py"
            )
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = id2label_map(self.model)

    def predict(
        self, text: str, max_length: int = 512
    ) -> list[tuple[str, str]]:
        """Return list of (subword_token, tag) for the given line."""
        text = (text or "").strip()
        if not text:
            return []

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits

        pred_ids = logits.argmax(dim=-1)[0].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        tags = [self.id2label.get(pid, "?") for pid in pred_ids]
        return list(zip(tokens, tags))


def parse_args():
    p = argparse.ArgumentParser(description="Run NER on one line of text.")
    p.add_argument(
        "--model_dir",
        type=Path,
        default=Path("saved_model/best"),
        help="Folder created by train.py (contains config.json, pytorch_model.bin, etc.).",
    )
    p.add_argument(
        "--text",
        type=str,
        default="2 cups all-purpose flour, 1 teaspoon salt, warm milk",
        help="Recipe-style line to tag.",
    )
    p.add_argument("--max_length", type=int, default=512)
    return p.parse_args()


def main():
    args = parse_args()
    predictor = NerPredictor(args.model_dir)
    pairs = predictor.predict(args.text, max_length=args.max_length)

    print(f"text: {args.text!r}\n")
    for tok, tag in pairs:
        print(f"{tok:>20}  {tag}")


if __name__ == "__main__":
    main()

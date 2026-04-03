---
name: Food NER best practices
overview: "Best-practice workflow for recipe token NER on TASTEset: treat it as token classification with a pretrained encoder, proper train/val/test discipline, ignored labels, and span-level metrics—implemented with a manual PyTorch loop (optional `transformers` only for the model weights)."
todos:
  - id: verify-tokenizer
    content: Confirm which pretrained checkpoint matches TASTEset input_ids (or plan to re-tokenize from recipes with alignment).
    status: pending
  - id: deps-train-script
    content: Extend requirements (torch, transformers, seqeval); add train.py with label2id, DataLoader, CE loss ignore -100.
    status: pending
  - id: val-split-metrics
    content: Add val split from train + seqeval entity F1; optional FOOD-only F1; final test eval.
    status: pending
  - id: checkpoint-readme
    content: Save best checkpoint + label map; short README run instructions (optional if user wants).
    status: pending
isProject: false
---

# Food NER (TASTEset): best practices and implementation plan

## What kind of problem this is

- **Task:** sequence labeling (token-level NER): each subword token gets one of ~19 BIO tags (`B-FOOD`, `I-FOOD`, `O`, …).
- **Not** many-to-one: it is **aligned many-to-many** (one label per model token, with `-100` meaning “ignore in loss”).
- **Standard architecture:** encoder-only Transformer (e.g. BERT) + linear **token classification** head. You do **not** need an LSTM; context is handled by self-attention.

```mermaid
flowchart LR
  subgraph data [Data]
    recipes[recipes tokens]
    hf[Tokenizer]
    ids[input_ids]
    labs[labels per subword]
  end
  subgraph model [Model]
    enc[BERT encoder]
    head[Linear num_labels]
  end
  recipes --> hf --> ids --> enc --> head --> logits
  labs --> loss[CrossEntropy ignore -100]
  head --> loss
```

## Best practices (what good teams usually do)

1. **Data discipline**
   - Keep **`test` untouched** until final evaluation (TASTEset already has `train` / `test`).
   - Because `train` is small (~490), carve a **`validation` split** from `train` (e.g. 10–15%) for early stopping / hyperparameter checks, **or** use k-fold cross-validation if you need stable numbers.
   - Document **label inventory** (`id2label` / `label2id`) from the dataset’s numeric `labels` + string `ner_tags` so the model’s `num_labels` matches.

2. **Token–label alignment**
   - Prefer **one tokenizer + one model name** end-to-end. TASTEset rows already contain `input_ids` and `labels`; those were produced for a **specific** checkpoint (IDs like `101`/`102` match typical BERT specials). **Either** use that same pretrained model **or** re-tokenize from `recipes` with your chosen model and realign labels (WordPiece alignment: first subword gets the tag, rest get `-100` or `X` then mask). Mixing arbitrary `input_ids` with a different vocabulary is incorrect.

3. **Loss and masking**
   - Use **`CrossEntropyLoss(ignore_index=-100)`** (or equivalent) so padding and non-predicted subwords do not affect training.
   - Respect **`prediction_mask`** (or your alignment rules) so evaluation only scores intended positions.

4. **Optimization**
   - **AdamW**, small LR for fine-tuning (e.g. **2e-5 to 5e-5**), a few epochs with early stopping on validation **entity F1** (not raw loss).
   - Optional: linear warmup, max grad norm clipping, weight decay.

5. **Metrics**
   - Report **span / entity F1** (e.g. via `seqeval`), not token accuracy alone—accuracy is misleading when `O` dominates (~46% in your EDA).
   - If the product goal is **food only**, also report **F1 restricted to `FOOD` spans** so the number matches the business question.

6. **Robustness**
   - **Seed** Python, NumPy, PyTorch (and CUDA if used) for reproducibility.
   - Save **best checkpoint** by validation F1; run **final test** once.
   - After training: **error analysis** on false positives/negatives for `FOOD` (annotation noise in small corpora is common).

7. **“Pure PyTorch” interpretation**
   - **Best practice:** write your own **train/eval loop**, `DataLoader`, optimizer, and backward pass.
   - **Still use** `transformers.AutoModelForTokenClassification` (or a hand-built head on `AutoModel`) for the BERT stack—reimplementing BERT in raw PyTorch is not a practical default.

## Suggested project layout (after you approve implementation)

| Piece | Role |
|--------|------|
| [requirements.txt](C:\Users\elias\Desktop\food-ner-pytorch\requirements.txt) | Add `torch`, `transformers`, `accelerate` (optional), `evaluate` + `seqeval` (or `seqeval` only) |
| `train.py` (new) | Argparse: model name, batch size, epochs, LR, seed; build `label2id`; `DataLoader`; train/eval loop; save `best.pt` + label map |
| `dataset_utils.py` (new, optional) | Load `dmargutierrez/TASTESet`, optional val split, collate with padding |
| [eda_tasteset.ipynb](C:\Users\elias\Desktop\food-ner-pytorch\eda_tasteset.ipynb) | Keep for EDA only; training can stay in script for reproducibility |
| [main.py](C:\Users\elias\Desktop\food-ner-pytorch\main.py) | Either leave as quick dataset smoke test or point users to `train.py` |

## Implementation order

1. Pin **pretrained model name** to match TASTEset’s tokenization (verify once by loading a row and comparing tokenizer decode length / specials, or use the dataset author’s documented checkpoint if available).
2. Build **label maps** from training data (all distinct `labels` values and corresponding `ner_tags` if needed).
3. Implement **`Dataset` + `collate_fn`** (pad `input_ids`, `attention_mask`, `labels` with `-100` for padding labels).
4. **`AutoModelForTokenClassification.from_pretrained(..., num_labels=...)`**, AdamW, CE loss, train loop + validation **seqeval F1**.
5. Final **test** evaluation; optional: **FOOD-only** F1 helper.

## Risks to call out

- **Small train set:** high variance; validation split or cross-val is important.
- **Label noise:** EDA showed odd token–tag pairs in places; expect ceiling below “perfect” unless labels are cleaned.

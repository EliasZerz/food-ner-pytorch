# Food NER (PyTorch)

Named-entity recognition for **recipe and ingredient text** using [TASTEset](https://huggingface.co/datasets/dmargutierrez/TASTESet) and **BERT** (`bert-base-uncased`). Training uses a plain PyTorch loop (no Hugging Face `Trainer`); tokenization and model loading use `transformers` and `datasets`.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ (recommended). GPU is optional; training and inference fall back to CPU.

## Train

Label maps are provided as `label2id.json` (and `id2label.json` for reference). The script loads the dataset, holds out part of `train` for validation, saves the best checkpoint by validation entity F1, then evaluates on the official `test` split.

```bash
python train.py
```

The best model is written to `saved_model/best/` (config, weights, tokenizer, copied `label2id.json`).

Useful options:

| Flag | Default | Notes |
|------|---------|--------|
| `--epochs` | 3 | |
| `--batch_size` | 8 | |
| `--lr` | 3e-5 | |
| `--val_ratio` | 0.15 | Fraction of `train` used for validation |
| `--output_dir` | `saved_model` | Best model: `output_dir/best` |
| `--max_train_batches` | 0 | Set `>0` for a quick smoke test |

## Predict (CLI)

After training:

```bash
python predict.py --text "2 cups flour and 1 tsp salt"
```

Default model path is `saved_model/best`. Override with `--model_dir`.

## Web UI (Gradio)

```bash
python ui.py
```

Open the URL printed in the terminal (default `http://127.0.0.1:7860`). Options: `--model_dir`, `--host`, `--port`, `--share 1` for a temporary public link.

## Project layout

| Path | Role |
|------|------|
| `train.py` | Training loop, validation, test F1, checkpoint export |
| `predict.py` | `NerPredictor` class and CLI |
| `ui.py` | Gradio demo |
| `label2id.json` | Tag → id map used at train time |
| `main.py` | Small script to inspect the Hugging Face dataset |
| `eda_tasteset.ipynb`, `01_tokenizer_check.ipynb`, `02_label_mapping.ipynb` | Exploratory / mapping notebooks |

Tags include entities such as food items, quantities, units, colors, processes, and related spans (BIO scheme).

## License

Follow the licenses of [TASTEset](https://huggingface.co/datasets/dmargutierrez/TASTESet), PyTorch, Hugging Face libraries, and BERT as applicable to your use case.

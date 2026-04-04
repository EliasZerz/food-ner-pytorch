"""
Simple web UI to try the trained NER model (Gradio).

  pip install -r requirements.txt
  python train.py          # once, to create saved_model/best
  python ui.py             # open the URL printed in the terminal

Optional:
  python ui.py --model_dir path/to/best --share 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr

from predict import NerPredictor


def parse_args():
    p = argparse.ArgumentParser(description="Gradio UI for TASTEset NER.")
    p.add_argument("--model_dir", type=Path, default=Path("saved_model/best"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument(
        "--share",
        type=int,
        default=0,
        help="1 = create a temporary public gradio.link (optional).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = args.model_dir

    predictor: NerPredictor | None = None

    def load_if_needed() -> NerPredictor:
        nonlocal predictor
        if predictor is None:
            predictor = NerPredictor(model_dir)
        return predictor

    def run_ner(text: str):
        text = (text or "").strip()
        if not text:
            return [], "Enter some text."
        try:
            p = load_if_needed()
        except FileNotFoundError as e:
            return [], str(e)
        rows = [[tok, tag] for tok, tag in p.predict(text)]
        return rows, f"Model: `{model_dir}`"

    try:
        load_if_needed()
        status = f"Loaded `{model_dir}`."
    except FileNotFoundError as e:
        status = str(e)

    with gr.Blocks(title="Recipe NER (TASTEset)") as demo:
        gr.Markdown(
            "### Food / recipe token tagging\n"
            "Paste an ingredient line or short instruction. "
            "Tags are subword-level (BERT), same as training."
        )
        gr.Markdown(status)
        text_in = gr.Textbox(
            label="Text",
            lines=3,
            placeholder="e.g. 2 cups flour, 1 tsp salt, warm milk",
            value="1 cup sugar and 2 large eggs",
        )
        run_btn = gr.Button("Tag text")
        table = gr.Dataframe(
            headers=["token", "tag"],
            label="Predictions",
            interactive=False,
        )
        info = gr.Markdown("")

        run_btn.click(fn=run_ner, inputs=text_in, outputs=[table, info])
        text_in.submit(fn=run_ner, inputs=text_in, outputs=[table, info])

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=bool(args.share),
    )


if __name__ == "__main__":
    main()

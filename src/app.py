"""Web UI Demo for Franco-Arabic to Egyptian Arabic Transliteration.

Uses Gradio to provide an interactive transliteration interface.
Runs strictly on CPU to avoid interfering with any ongoing GPU training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import gradio as gr

from src.models import (
    AttentionDecoder,
    AttentionEncoder,
    AttentionSeq2SeqModel,
    Seq2SeqDecoder,
    Seq2SeqEncoder,
    Seq2SeqModel,
    TransformerSeq2SeqModel,
)
from src.sanitization import clean_franco
from src.vocab import CharVocab, WordVocab

DEFAULT_CHECKPOINT = Path("checkpoints/transformer_300k_20ep/best_model.pt")
DEFAULT_VOCAB_DIR = Path("checkpoints/transformer_300k_20ep/vocab")

# Global model state
CURRENT_MODEL = None
SRC_VOCAB = None
TGT_VOCAB = None
MODEL_INFO = ""


def load_model(checkpoint_path: Path, vocab_dir: Path) -> str:
    """Loads model weights and vocabularies strictly onto CPU."""
    global CURRENT_MODEL, SRC_VOCAB, TGT_VOCAB, MODEL_INFO

    if not checkpoint_path.exists():
        return f"Checkpoint not found at: {checkpoint_path}"

    src_vocab_path = vocab_dir / "src_vocab.json"
    tgt_vocab_path = vocab_dir / "tgt_vocab.json"
    if not src_vocab_path.exists() or not tgt_vocab_path.exists():
        return f"Vocabularies not found in: {vocab_dir}"

    device = torch.device("cpu")

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt.get("args", {})
    epoch = ckpt.get("epoch", "Unknown")
    cer = ckpt.get("cer", float("nan"))
    model_type = args.get("model_type", "attention")
    embedding_type = args.get("embedding_type", "trainable_char")
    embed_dim = args.get("embed_dim", 64)
    hidden_dim = args.get("hidden_dim", 128)
    num_layers = args.get("num_layers", 1)

    # Load vocabularies
    if embedding_type == "word":
        SRC_VOCAB = WordVocab.load(src_vocab_path)
        TGT_VOCAB = WordVocab.load(tgt_vocab_path)
    else:
        SRC_VOCAB = CharVocab.load(src_vocab_path)
        TGT_VOCAB = CharVocab.load(tgt_vocab_path)

    # Initialize model on CPU
    if model_type == "transformer":
        model = TransformerSeq2SeqModel(
            input_vocab_size=len(SRC_VOCAB),
            output_vocab_size=len(TGT_VOCAB),
            d_model=hidden_dim,
            nhead=args.get("nhead", 4),
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=hidden_dim * 4,
            device=device,
        )
    elif model_type == "attention":
        encoder = AttentionEncoder(
            input_vocab_size=len(SRC_VOCAB),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            embedding_type=embedding_type,
        )
        decoder = AttentionDecoder(
            output_vocab_size=len(TGT_VOCAB),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            encoder_hidden_dim=hidden_dim * 2,
        )
        model = AttentionSeq2SeqModel(encoder, decoder, device=device)
    else:
        encoder = Seq2SeqEncoder(
            input_vocab_size=len(SRC_VOCAB),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            embedding_type=embedding_type,
            rnn_type=args.get("rnn_type", "rnn"),
        )
        decoder = Seq2SeqDecoder(
            output_vocab_size=len(TGT_VOCAB),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rnn_type=args.get("rnn_type", "rnn"),
        )
        model = Seq2SeqModel(encoder, decoder, device=device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    CURRENT_MODEL = model

    total_params = sum(p.numel() for p in model.parameters())
    MODEL_INFO = (
        f"**Model Loaded**: `{model_type.upper()}` ({embedding_type})\n\n"
        f"**Checkpoint Epoch**: `{epoch}` | **Validation CER**: `{cer:.4f}` | **Device**: `CPU (Zero GPU impact)` | **Parameters**: `{total_params:,}`"
    )
    return MODEL_INFO


def transliterate_line(line: str) -> str:
    """Transliterates a single line of Franco text to Arabic script."""
    if not line.strip():
        return ""

    cleaned = clean_franco(line).lower()
    if not cleaned:
        return ""

    if hasattr(SRC_VOCAB, "encode_text"):
        tokens = SRC_VOCAB.encode_text(cleaned, add_sos=False, add_eos=True)
    else:
        tokens = SRC_VOCAB.encode(list(cleaned), add_sos=False, add_eos=True)

    src_tensor = torch.tensor([tokens], dtype=torch.long, device=torch.device("cpu"))

    with torch.no_grad():
        pred_tokens = CURRENT_MODEL.generate(src_tensor, max_len=len(tokens) * 3 + 20)

    if hasattr(TGT_VOCAB, "decode_to_text"):
        return TGT_VOCAB.decode_to_text(pred_tokens[0].cpu().tolist())
    else:
        chars = TGT_VOCAB.decode(pred_tokens[0].cpu().tolist())
        return "".join(chars)


def transliterate(franco_text: str) -> str:
    """Handles full text input, preserving newlines."""
    if CURRENT_MODEL is None:
        return "Model not loaded. Please click 'Reload Model Checkpoint'."
    if not franco_text or not franco_text.strip():
        return ""

    lines = franco_text.split("\n")
    translated_lines = [transliterate_line(l) for l in lines]
    return "\n".join(translated_lines)


def build_app(checkpoint_path: Path, vocab_dir: Path) -> gr.Blocks:
    status_msg = load_model(checkpoint_path, vocab_dir)

    custom_css = """
    .arabic-output textarea {
        direction: rtl !important;
        text-align: right !important;
        font-size: 1.35rem !important;
        line-height: 1.8 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    }
    .franco-input textarea {
        font-size: 1.15rem !important;
        font-family: monospace, sans-serif !important;
    }
    """

    with gr.Blocks(title="Franco to Egyptian Arabic Transliteration", css=custom_css) as demo:
        gr.Markdown(
            "# Egyptian Franco-Arabic to Arabic Script Transliteration\n"
            "**Natural Language Processing Project (Fall 2026) Demo**"
        )

        with gr.Row():
            info_markdown = gr.Markdown(status_msg)

        with gr.Row():
            with gr.Column():
                input_box = gr.Textbox(
                    label="Input Franco-Arabic (Arabizi)",
                    placeholder="Type or paste Franco text here... (e.g. 'ana 3ayz aroo7 el gam3a')",
                    lines=4,
                    elem_classes=["franco-input"],
                )
                with gr.Row():
                    btn_submit = gr.Button("Transliterate ✨", variant="primary")
                    btn_clear = gr.Button("Clear")

            with gr.Column():
                output_box = gr.Textbox(
                    label="Output Egyptian Arabic Script (العربية)",
                    lines=4,
                    interactive=False,
                    elem_classes=["arabic-output"],
                )
                btn_reload = gr.Button("🔄 Reload Latest Checkpoint", variant="secondary")

        gr.Markdown("### Examples from Project Document:")
        examples = [
            ["ana 3ayz aroo7 el gam3a"],
            ["enta 3amel eh?"],
            ["ana mesh fahm el mawdoo3"],
            ["momken tesa3edny?"],
            ["ya nhar abyad! shoft el video dah?"],
            ["fe kam makal keda nzlou mo2akran 3an el mawdoo3"],
        ]
        gr.Examples(
            examples=examples,
            inputs=[input_box],
            outputs=[output_box],
            fn=transliterate,
            cache_examples=False,
        )

        # Wire events
        btn_submit.click(
            fn=transliterate,
            inputs=[input_box],
            outputs=[output_box],
        )
        input_box.submit(
            fn=transliterate,
            inputs=[input_box],
            outputs=[output_box],
        )
        btn_clear.click(
            fn=lambda: ("", ""),
            inputs=None,
            outputs=[input_box, output_box],
        )
        btn_reload.click(
            fn=lambda: load_model(checkpoint_path, vocab_dir),
            inputs=None,
            outputs=[info_markdown],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Franco-Arabic Transliteration Web UI")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to best_model.pt checkpoint.",
    )
    parser.add_argument(
        "--vocab-dir",
        type=Path,
        default=DEFAULT_VOCAB_DIR,
        help="Directory containing vocab JSON files.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host interface.")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on.")
    parser.add_argument("--share", action="store_true", help="Generate public Gradio link.")

    args = parser.parse_args()
    demo = build_app(args.checkpoint, args.vocab_dir)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

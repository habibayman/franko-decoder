"""Interactive Gradio web demo for Egyptian Arabizi to Arabic transliteration.

Usage:
  uv run python src/demo.py
  uv run python src/demo.py --l2r final_models/transformer_80m_l2r.pt final_models/transformer_46m_l2r.pt \
                            --r2l final_models/transformer_80m_r2l.pt final_models/transformer_46m_r2l.pt
"""
import argparse
import os
import sys
import time
import gradio as gr
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import PureMBREnsemble

DEFAULT_L2R = ["final_models/transformer_80m_l2r.pt", "final_models/transformer_46m_l2r.pt"]
DEFAULT_R2L = ["final_models/transformer_80m_r2l.pt", "final_models/transformer_46m_r2l.pt"]

EXAMPLES = [
    ["ana 3ayz aroo7 el gam3a"],
    ["enta 3amel eh?"],
    ["ana mesh fahm el mawdoo3"],
    ["momken tesa3edny?"],
    ["Ya gama3a elnaharda kan yom gameel awy w elgaw kan to7fa! Ba2aly kteer ma 5aragtsh ma3 sa7aby."],
]


def resolve_defaults(paths, flag):
    if paths:
        return paths
    found = [p for p in (DEFAULT_L2R if flag == "l2r" else DEFAULT_R2L) if os.path.isfile(p)]
    return found


def build_app(ensemble: PureMBREnsemble, model_summary: str) -> gr.Blocks:
    def transliterate(text: str, beam: int):
        if not text or not text.strip():
            return "", ""
        ensemble.beam = int(beam)
        t0 = time.perf_counter()
        out = ensemble([text], max_len=340)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        status = f"Done in {ms:.0f} ms | {model_summary} | beam={int(beam)}"
        return out, status

    with gr.Blocks(title="Egyptian Arabizi to Arabic Transliteration") as demo:
        gr.Markdown(
            "# Egyptian Arabizi to Arabic Transliteration\n"
            "Enter Egyptian Franco/Arabizi text (including digits like `2`, `3`, `5`, `7`, `9`) "
            "to transliterate it into Egyptian Arabic script."
        )
        with gr.Row():
            inp = gr.Textbox(
                label="Egyptian Arabizi (Franco)",
                placeholder="e.g. ana 3ayz aroo7 el gam3a...",
                lines=5,
            )
            out = gr.Textbox(
                label="Egyptian Arabic Script",
                lines=5,
                rtl=True,
                interactive=False,
            )
        with gr.Row():
            btn = gr.Button("Transliterate", variant="primary")
            clear = gr.Button("Clear")
            beam = gr.Slider(minimum=1, maximum=8, value=ensemble.beam, step=1, label="L2R Beam Size")
        status = gr.Markdown("")

        gr.Examples(examples=EXAMPLES, inputs=[inp], outputs=[out, status], fn=lambda x: transliterate(x, ensemble.beam))

        btn.click(fn=transliterate, inputs=[inp, beam], outputs=[out, status])
        inp.submit(fn=transliterate, inputs=[inp, beam], outputs=[out, status])
        clear.click(fn=lambda: ("", "", ""), outputs=[inp, out, status])
    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch Gradio demo for Arabizi to Arabic transliteration.")
    parser.add_argument("--l2r", nargs="+", default=None, help="L2R TransformerV2 checkpoint(s)")
    parser.add_argument("--r2l", nargs="*", default=None, help="R2L TransformerV2 checkpoint(s)")
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--low-vram", action="store_true", help="Load one checkpoint at a time instead of keeping all loaded")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    l2r_paths = resolve_defaults(args.l2r, "l2r")
    r2l_paths = resolve_defaults(args.r2l, "r2l") if args.r2l is None else args.r2l
    if not l2r_paths:
        parser.error("Provide --l2r checkpoints (or place transformer_*.pt in final_models/)")

    device = torch.device(args.device) if args.device else None
    print(f"Loading {len(l2r_paths)} L2R + {len(r2l_paths)} R2L model(s)...", flush=True)
    ensemble = PureMBREnsemble(
        l2r_paths=l2r_paths,
        r2l_paths=r2l_paths,
        beam=args.beam,
        arabic_only=True,
        length_guard=True,
        max_tokens=16000,
        use_bf16=args.bf16,
        low_vram=args.low_vram,
        device=device,
    )
    summary = f"{len(l2r_paths)} L2R + {len(r2l_paths)} R2L Pure MBR ({ensemble.device})"
    app = build_app(ensemble, summary)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

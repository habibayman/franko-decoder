"""
Generate a self-contained, ready-to-run Kaggle .ipynb notebook wired to
https://www.kaggle.com/datasets/bedosaber77/nlp-dataset-cmp27

By default (--embed-repo), bundles src/, scripts/, and configs/ into Cell 1 as a
compact base64 tar.gz (~25 KB) so Kaggle needs ZERO GitHub tokens and always runs
your exact local code & exact configs/dev_ids.json split.

Usage:
  .venv/bin/python scripts/make_kaggle_notebook.py \
      --model transformer --size base \
      --tokenizer sp_bpe_4k.model --sampling-alpha 0.1 \
      --max-steps 40000 \
      --out notebooks/kaggle_train_transformer_base.ipynb
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ("src", "scripts", "configs")
EXCLUDE_NAMES = {"__pycache__", ".pytest_cache"}


def bundle_repo_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for dname in INCLUDE_DIRS:
            dpath = ROOT / dname
            if not dpath.exists():
                continue
            for p in sorted(dpath.rglob("*")):
                if any(part in EXCLUDE_NAMES for part in p.parts):
                    continue
                if p.is_file() and p.suffix in {".py", ".json", ".yaml", ".yml"}:
                    tar.add(p, arcname=str(p.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook(args: argparse.Namespace) -> dict:
    run_name = f"{args.model}_{args.size}_{Path(args.tokenizer).stem}"
    if args.strict_pure:
        run_name += "_v2pure"
    if args.keep_tashkeel:
        run_name += "_tashkeel"
    data_dir = args.data_dir.rstrip("/")
    configs_dir = args.configs_dir.rstrip("/")
    tok_dir = f"{data_dir}/tokenizers"
    tok_rel = f"{tok_dir}/{args.tokenizer}"

    if args.git_clone:
        setup_code = f"""import os, subprocess, torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
if not os.path.exists("franko-decoder"):
    subprocess.run(["git", "clone", "-b", "{args.git_branch}", "{args.git_url}"], check=True)
os.chdir("franko-decoder")
print("Working dir:", os.getcwd())"""
    else:
        payload = bundle_repo_b64()
        setup_code = f"""import base64, io, os, tarfile, torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
os.makedirs("franko-decoder", exist_ok=True)
PAYLOAD_B64 = "{payload}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:gz") as tar:
    tar.extractall("franko-decoder")
os.chdir("franko-decoder")
print("Extracted repo into:", os.getcwd())"""

    install_code = "!pip -q install rapidfuzz sentencepiece"

    split_extra = ""
    if args.strict_pure:
        split_extra += " --strict-pure"
    if args.normalize_train_digits:
        split_extra += " --normalize-train-digits"
    if args.keep_tashkeel:
        split_extra += " --keep-tashkeel"

    splits_code = f"""import glob, os
matches = glob.glob("/kaggle/input/**/dataset.csv", recursive=True)
assert matches, "dataset.csv not found! Attach Kaggle dataset: bedosaber77/nlp-dataset-cmp27"
DATASET_CSV = matches[0]
print("Found dataset:", DATASET_CSV)

if not os.path.exists("{data_dir}/train_lines.jsonl"):
    !python scripts/build_splits.py "{{DATASET_CSV}}" \\
        --dev-ids-file {configs_dir}/dev_ids.json \\
        --dev-fast-ids-file {configs_dir}/dev_fast_ids.json \\
        --configs-dir {configs_dir} \\
        --data-dir {data_dir}{split_extra}
else:
    print("Splits already exist in {data_dir}, skipping build_splits.py")"""

    tok_extra = " --keep-tashkeel" if args.keep_tashkeel else ""
    tok_code = f"""import os
if not os.path.exists("{tok_rel}"):
    !python scripts/train_tokenizers.py \\
        --train {data_dir}/train_lines.jsonl \\
        --dev {data_dir}/dev_docs.jsonl \\
        --out-dir {tok_dir} \\
        --sp-vocab {args.sp_vocab} \\
        --sample-lines {args.tok_sample_lines}{tok_extra}
else:
    print("Tokenizer already exists: {tok_rel}")"""

    extra_train_flags = ""
    if args.dropout is not None:
        extra_train_flags += f" \\\n    --dropout {args.dropout}"
    if args.label_smoothing is not None:
        extra_train_flags += f" \\\n    --label-smoothing {args.label_smoothing}"
    if args.keep_tashkeel:
        extra_train_flags += " \\\n    --keep-tashkeel"

    train_code = f"""import os
OUT_DIR = "outputs/{run_name}"
RESUME_FLAG = f"--resume {{OUT_DIR}}/last.pt" if os.path.exists(f"{{OUT_DIR}}/last.pt") else ""

!python scripts/train.py \\
    --model {args.model} \\
    --size {args.size} \\
    --tokenizer {tok_rel} \\
    --train-file {data_dir}/train_lines.jsonl \\
    --dev-file {data_dir}/dev_docs.jsonl \\
    --dev-fast-ids {configs_dir}/dev_fast_ids.json \\
    --sampling-alpha {args.sampling_alpha} \\
    --max-tokens {args.max_tokens} \\
    --max-seq-len {args.max_seq_len} \\
    --max-chunk-chars {args.max_chunk_chars} \\
    --grad-accum {args.grad_accum} \\
    --lr {args.lr} \\
    --warmup-steps {args.warmup_steps} \\
    --max-steps {args.max_steps} \\
    --eval-every {args.eval_every} \\
    --save-every {args.save_every}{extra_train_flags} \\
    --fp16 \\
    --output-dir "{{OUT_DIR}}" \\
    {{RESUME_FLAG}}"""

    eval_extra = " --keep-tashkeel" if args.keep_tashkeel else ""
    eval_code = f"""OUT_DIR = "outputs/{run_name}"
!python scripts/decode.py \\
    --ckpt "{{OUT_DIR}}/best.pt" \\
    --tokenizer {tok_rel} \\
    --input {data_dir}/dev_docs.jsonl \\
    --out "{{OUT_DIR}}/dev_preds_beam4.jsonl" \\
    --beam-size 4 --batch-lines 64 --max-seq-len {args.max_seq_len} --max-chunk-chars {args.max_chunk_chars} --fp16

!python scripts/evaluate.py \\
    --gold {data_dir}/dev_docs.jsonl \\
    --pred "{{OUT_DIR}}/dev_preds_beam4.jsonl"{eval_extra}"""

    zip_code = f"""import os, zipfile
OUT_DIR = "outputs/{run_name}"
BUNDLE_PATH = "/kaggle/working/{run_name}_bundle.zip"
files = [
    f"{{OUT_DIR}}/best.pt",
    f"{{OUT_DIR}}/run_info.json",
    f"{{OUT_DIR}}/train_log.jsonl",
    f"{{OUT_DIR}}/dev_preds_beam4.jsonl",
    "{tok_rel}",
]
with zipfile.ZipFile(BUNDLE_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        if os.path.exists(p):
            zf.write(p, arcname=os.path.basename(p))
            print("Packed:", p)
        else:
            print("Missing (skipped):", p)
print(f"Bundle ready: {{BUNDLE_PATH}} ({{os.path.getsize(BUNDLE_PATH)/1e6:.1f}} MB)")"""

    cells = [
        md_cell(
            f"# Franko-Decoder Kaggle Training (`{args.model}` / `{args.size}` / `{args.tokenizer}`)\n\n"
            "1. Attach Kaggle dataset: `bedosaber77/nlp-dataset-cmp27`\n"
            "2. Enable **GPU T4** (Settings → Accelerator → GPU T4 x1)\n"
            "3. Click **Run All** — checkpoints & logs are saved to `/kaggle/working/franko-decoder/outputs/` "
            f"and auto-bundled into `/kaggle/working/{run_name}_bundle.zip`."
        ),
        code_cell(setup_code),
        code_cell(install_code),
        md_cell(f"## 1. Build Leak-Free Splits (Exact `{configs_dir}/dev_ids.json` Parity)"),
        code_cell(splits_code),
        md_cell("## 2. Train Tokenizers"),
        code_cell(tok_code),
        md_cell("## 3. Train Model (Auto-Resumes from `last.pt` if Present)"),
        code_cell(train_code),
        md_cell("## 4. Full 3,000-Doc Beam Search Decode & CER/WER/EM Evaluation"),
        code_cell(eval_code),
        md_cell("## 5. Package Download Bundle (Checkpoint + Matching Tokenizer + Logs + Preds)"),
        code_cell(zip_code),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer", choices=["transformer", "transformer_v2"])
    ap.add_argument("--size", default="base", choices=["small", "medium", "base", "large"])
    ap.add_argument("--tokenizer", default="sp_bpe_4k.model")
    ap.add_argument("--sp-vocab", type=int, default=4000)
    ap.add_argument("--strict-pure", action="store_true")
    ap.add_argument("--normalize-train-digits", action="store_true")
    ap.add_argument("--keep-tashkeel", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--sampling-alpha", type=float, default=0.1)
    ap.add_argument("--tok-sample-lines", type=int, default=250_000)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--max-chunk-chars", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--git-clone", action="store_true", help="Clone from GitHub instead of embedding repo")
    ap.add_argument("--git-url", default="https://github.com/habibayman/franko-decoder.git")
    ap.add_argument("--git-branch", default="og-experimenting")
    ap.add_argument("--out", default="notebooks/kaggle_train_transformer_base.ipynb")
    args = ap.parse_args()

    nb = build_notebook(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote Kaggle notebook ({out_path.stat().st_size / 1024:.1f} KB) -> {out_path}")


if __name__ == "__main__":
    main()

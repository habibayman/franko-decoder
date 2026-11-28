#!/usr/bin/env python3
"""Champion Training Run: 300,000 Clean Sentences x 20 Epochs.

Model Architecture:
- Transformer Deep (4 Encoder Layers, 4 Decoder Layers, 256 d_model, 8 attention heads, 1024 FFN)
- Pre-LN (norm_first=True) with GELU activation
- Sinusoidal Positional Encoding (up to 500 characters)
- Clean standard greedy decoding (repetition penalty removed)

Data Configuration:
- Source: data/custom_splits/train_sentences_300k.csv (300,000 clean lowercased sentence pairs)
- Validation: data/custom_splits/dev_sentences_clean.csv (10,000 clean sentence pairs)
- Ratio filter strictly enforced: 0.6 <= len(Franco) / len(Egyptian) <= 2.2
- Tashkeel stripped on target Egyptian Arabic
- Learning Rate: 0.0004 with CosineAnnealingLR down to 1e-5
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
CHECKPOINT_DIR = ROOT / "checkpoints/transformer_300k_20ep"
STATUS_FILE = ROOT / "champion_status.txt"
OVERNIGHT_STATUS_FILE = ROOT / "overnight_status.txt"
LOG_FILE = LOG_DIR / "champion_300k.log"

LOG_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

logger = logging.getLogger("champion_runner")
logger.setLevel(logging.INFO)

file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(file_handler)

stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(stream_handler)


def update_status(epoch_str: str, details: str) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"""======================================================================
               CHAMPION 300K 20-EPOCH TRAINING STATUS
======================================================================
Last Updated:  {now_str}
Progress:      {epoch_str}
Details:       {details}

Commands to inspect from SSH:
  Live Log:    tail -f logs/champion_300k.log
  GPU Usage:   nvidia-smi
  Quick View:  cat champion_status.txt
======================================================================
"""
    for sf in [STATUS_FILE, OVERNIGHT_STATUS_FILE]:
        try:
            with open(sf, "w", encoding="utf-8") as f:
                f.write(msg)
        except Exception:
            pass


def main() -> None:
    logger.info("================================================================================")
    logger.info("   Starting Champion Training: Transformer Deep (300k Sentences x 20 Epochs)   ")
    logger.info("================================================================================")

    train_path = "data/custom_splits/train_sentences_300k.csv"
    dev_path = "data/custom_splits/dev_sentences_clean.csv"
    save_dir = "checkpoints/transformer_300k_20ep"

    cmd = [
        "uv", "run", "python", "src/train.py",
        "--model-type", "transformer",
        "--embedding-type", "trainable_char",
        "--train-path", train_path,
        "--dev-path", dev_path,
        "--save-dir", save_dir,
        "--max-train-samples", "300000",
        "--max-dev-samples", "2000",
        "--epochs", "20",
        "--batch-size", "64",
        "--lr", "0.0004",
        "--scheduler", "cosine",
        "--hidden-dim", "256",
        "--num-layers", "4",
        "--nhead", "8",
        "--max-seq-len", "200",
    ]

    best_ckpt = ROOT / save_dir / "best_model.pt"
    if best_ckpt.exists():
        cmd.extend(["--resume", str(best_ckpt)])
        logger.info("Found existing checkpoint %s, resuming training from latest saved epoch!", best_ckpt)

    update_status("Initializing", "Loading 300,000 clean sentences and building vocab...")
    start_t = time.time()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    with open(LOG_FILE, "a", encoding="utf-8") as log_f:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()

            # Live status parsing from train.py stdout
            if "Epoch " in line and "starting" in line:
                update_status(line.strip().split("starting")[0], "Training epoch in progress...")
            elif "Val Loss:" in line and "CER:" in line:
                update_status("Epoch Complete", line.strip())

    proc.wait()
    total_min = (time.time() - start_t) / 60

    if proc.returncode == 0:
        logger.info("Training completed successfully in %.1f minutes!", total_min)
        update_status("COMPLETE", f"20 epochs finished successfully in {total_min:.1f} minutes! Best model in {save_dir}/best_model.pt")
    else:
        logger.error("Training failed with return code %d after %.1f minutes.", proc.returncode, total_min)
        update_status("FAILED", f"Process exited with code {proc.returncode} after {total_min:.1f} minutes.")


if __name__ == "__main__":
    main()

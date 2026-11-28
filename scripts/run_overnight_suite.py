#!/usr/bin/env python3
"""Overnight Autonomous Training Suite for Franco-to-Arabic Transliteration.

Sequentially executes:
1. Transformer Flagship (3L-128D, 4 heads, 200k clean sentences, Cosine LR)
2. Transformer Deep/Wide (4L-256D, 8 heads, 200k clean sentences, Cosine LR)
3. BiLSTM + Bahdanau Attention (2L-256D, 100k clean sentences)
4. GRU Seq2Seq + One-Hot Encoding (1L-128D, 50k clean sentences)
5. Comprehensive Comparative Benchmark & Report Generation

Writes live progress to 'overnight_status.txt' and detailed logs to 'logs/overnight_suite.log'.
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

# Paths
ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
REPORT_DIR = ROOT / "reports"
CHECKPOINT_DIR = ROOT / "checkpoints"
STATUS_FILE = ROOT / "overnight_status.txt"
LOG_FILE = LOG_DIR / "overnight_suite.log"

LOG_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Logger setup
logger = logging.getLogger("overnight_suite")
logger.setLevel(logging.INFO)

file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(file_handler)

stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(stream_handler)


def update_status(stage_name: str, stage_idx: int, total_stages: int, details: str = "") -> None:
    """Updates the quick-glance status file for SSH checks."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status_content = f"""======================================================================
               OVERNIGHT TRAINING SUITE STATUS
======================================================================
Last Updated:  {now_str}
Current Stage: [{stage_idx}/{total_stages}] {stage_name}
Status:        {details}

Commands to inspect from SSH:
  Live Log:    tail -f logs/overnight_suite.log
  GPU Usage:   nvidia-smi
  Quick View:  cat overnight_status.txt
======================================================================
"""
    try:
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            f.write(status_content)
    except Exception as e:
        logger.warning("Failed to update status file: %s", e)


def run_command(cmd: list[str], description: str) -> bool:
    """Executes a command streaming stdout/stderr into the log file."""
    logger.info("Starting: %s", description)
    logger.info("Command: %s", " ".join(cmd))
    start_t = time.time()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    try:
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

        proc.wait()
        elapsed = time.time() - start_t
        if proc.returncode == 0:
            logger.info("Finished: %s in %.1f minutes.", description, elapsed / 60)
            return True
        else:
            logger.error("Failed: %s (code %d) after %.1f minutes.", description, proc.returncode, elapsed / 60)
            return False

    except Exception as e:
        logger.exception("Exception running %s: %s", description, e)
        return False


def build_final_report(experiments: list[dict]) -> None:
    """Reads all history JSONs and compiles the comprehensive report markdown & JSON."""
    logger.info("Compiling final overnight comparison report...")
    results = []

    for exp in experiments:
        ckpt_dir = Path(exp["save_dir"])
        history_file = ckpt_dir / "history.json"
        best_model_file = ckpt_dir / "best_model.pt"

        if not history_file.exists():
            continue

        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)

            if not history:
                continue

            # Find best epoch based on lowest CER
            best_epoch = min(history, key=lambda x: x.get("cer", float("inf")))
            total_time_min = sum(x.get("time_sec", 0) for x in history) / 60

            results.append({
                "name": exp["name"],
                "architecture": exp["architecture"],
                "embedding": exp["embedding"],
                "epochs_trained": len(history),
                "best_epoch": best_epoch["epoch"],
                "cer": best_epoch["cer"],
                "wer": best_epoch.get("wer", float("nan")),
                "exact_match": best_epoch.get("exact_match", float("nan")),
                "val_loss": best_epoch.get("val_loss", float("nan")),
                "train_time_min": round(total_time_min, 1),
                "checkpoint": str(best_model_file),
            })
        except Exception as e:
            logger.warning("Error reading results for %s: %s", exp["name"], e)

    # Sort results by CER (lowest is best)
    results.sort(key=lambda x: x["cer"])

    # Save JSON summary
    summary_json_path = REPORT_DIR / "overnight_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Generate Markdown Table
    md_lines = [
        "# Overnight Training Suite - Final Comparative Report",
        f"*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "## Summary Comparison Table",
        "",
        "| Rank | Model Name | Architecture | Representation | Epochs | Best CER (%) | Best WER (%) | Exact Match (%) | Val Loss | Train Time |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rank, r in enumerate(results, 1):
        cer_pct = f"{r['cer'] * 100:.2f}%"
        wer_pct = f"{r['wer'] * 100:.2f}%" if not (r['wer'] != r['wer']) else "N/A"
        em_pct = f"{r['exact_match'] * 100:.2f}%" if not (r['exact_match'] != r['exact_match']) else "N/A"
        val_loss = f"{r['val_loss']:.4f}"
        md_lines.append(
            f"| **#{rank}** | **{r['name']}** | {r['architecture']} | `{r['embedding']}` | {r['epochs_trained']} | **{cer_pct}** | {wer_pct} | {em_pct} | {val_loss} | {r['train_time_min']}m |"
        )

    md_lines.extend([
        "",
        "---",
        "## Key Findings for Project Deliverable",
        "- **Evaluation Metric**: Character Error Rate (CER) is the primary competition and evaluation metric.",
        "- **Feature Representations Evaluated**: `trainable_char`, `one_hot`, and character positional embeddings.",
        "- **Model Architectures Compared**: Transformer Seq2Seq vs. BiLSTM + Bahdanau Attention vs. Recurrent Seq2Seq.",
        "",
        f"Best overall model checkpoint: `{results[0]['checkpoint'] if results else 'None'}`",
    ])

    summary_md_path = REPORT_DIR / "overnight_summary.md"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    logger.info("Report generated successfully at: %s", summary_md_path)


def main() -> None:
    logger.info("================================================================================")
    logger.info("   Starting Autonomous Overnight Training Suite for Franco Transliteration      ")
    logger.info("================================================================================")

    # 1. Dataset Verification
    train_path = "data/custom_splits/train_sentences_200k.csv"
    dev_path = "data/custom_splits/dev_sentences_10k.csv"

    if not (ROOT / train_path).exists() or not (ROOT / dev_path).exists():
        logger.error("Dataset files missing! Please ensure %s and %s exist.", train_path, dev_path)
        sys.exit(1)

    # 2. Define Experiments
    experiments = [
        # Stage 1: Flagship Transformer (User's primary model)
        {
            "name": "Transformer Flagship (3L-128D)",
            "architecture": "Transformer Seq2Seq",
            "embedding": "trainable_char",
            "save_dir": "checkpoints/transformer_200k_flagship",
            "cmd": [
                "uv", "run", "python", "src/train.py",
                "--model-type", "transformer",
                "--embedding-type", "trainable_char",
                "--train-path", train_path,
                "--dev-path", dev_path,
                "--save-dir", "checkpoints/transformer_200k_flagship",
                "--max-train-samples", "200000",
                "--max-dev-samples", "2000",
                "--epochs", "15",
                "--batch-size", "64",
                "--lr", "0.0005",
                "--scheduler", "cosine",
                "--hidden-dim", "128",
                "--num-layers", "3",
                "--nhead", "4",
                "--max-seq-len", "200",
            ],
        },
        # Stage 2: Deep & Wide Transformer (Exploration of Scaling)
        {
            "name": "Transformer Deep (4L-256D)",
            "architecture": "Transformer Seq2Seq",
            "embedding": "trainable_char",
            "save_dir": "checkpoints/transformer_256d_deep",
            "cmd": [
                "uv", "run", "python", "src/train.py",
                "--model-type", "transformer",
                "--embedding-type", "trainable_char",
                "--train-path", train_path,
                "--dev-path", dev_path,
                "--save-dir", "checkpoints/transformer_256d_deep",
                "--max-train-samples", "200000",
                "--max-dev-samples", "2000",
                "--epochs", "12",
                "--batch-size", "64",
                "--lr", "0.0003",
                "--scheduler", "cosine",
                "--hidden-dim", "256",
                "--num-layers", "4",
                "--nhead", "8",
                "--max-seq-len", "200",
            ],
        },
        # Stage 3: BiLSTM + Bahdanau Additive Attention (Architecture Comparison)
        {
            "name": "BiLSTM + Bahdanau Attention",
            "architecture": "BiLSTM-Attention",
            "embedding": "trainable_char",
            "save_dir": "checkpoints/bilstm_attention_100k",
            "cmd": [
                "uv", "run", "python", "src/train.py",
                "--model-type", "attention",
                "--embedding-type", "trainable_char",
                "--train-path", train_path,
                "--dev-path", dev_path,
                "--save-dir", "checkpoints/bilstm_attention_100k",
                "--max-train-samples", "100000",
                "--max-dev-samples", "2000",
                "--epochs", "8",
                "--batch-size", "64",
                "--lr", "0.001",
                "--embed-dim", "128",
                "--hidden-dim", "256",
                "--num-layers", "2",
                "--max-seq-len", "180",
            ],
        },
        # Stage 4: Recurrent Seq2Seq with One-Hot Representation (Feature Representation Comparison)
        {
            "name": "Seq2Seq GRU + One-Hot Encoding",
            "architecture": "Seq2Seq [GRU]",
            "embedding": "one_hot",
            "save_dir": "checkpoints/gru_one_hot_50k",
            "cmd": [
                "uv", "run", "python", "src/train.py",
                "--model-type", "seq2seq",
                "--rnn-type", "gru",
                "--embedding-type", "one_hot",
                "--train-path", train_path,
                "--dev-path", dev_path,
                "--save-dir", "checkpoints/gru_one_hot_50k",
                "--max-train-samples", "50000",
                "--max-dev-samples", "1000",
                "--epochs", "5",
                "--batch-size", "64",
                "--lr", "0.001",
                "--hidden-dim", "128",
                "--num-layers", "1",
                "--max-seq-len", "150",
            ],
        },
    ]

    total_stages = len(experiments)
    start_all = time.time()

    for idx, exp in enumerate(experiments, 1):
        update_status(
            stage_name=exp["name"],
            stage_idx=idx,
            total_stages=total_stages,
            details=f"Training started (Epochs planned: {exp['cmd'][exp['cmd'].index('--epochs') + 1]})",
        )

        success = run_command(exp["cmd"], f"Stage {idx}/{total_stages}: {exp['name']}")

        update_status(
            stage_name=exp["name"],
            stage_idx=idx,
            total_stages=total_stages,
            details=f"Completed (Status: {'SUCCESS' if success else 'FAILED'})",
        )

        # Interim report compilation after every stage
        build_final_report(experiments)

    total_elapsed = (time.time() - start_all) / 3600
    logger.info("================================================================================")
    logger.info("  All %d stages completed in %.2f hours!                                        ", total_stages, total_elapsed)
    logger.info("================================================================================")

    update_status(
        stage_name="COMPLETE",
        stage_idx=total_stages,
        total_stages=total_stages,
        details=f"All models trained successfully in {total_elapsed:.2f} hours. See reports/overnight_summary.md",
    )


if __name__ == "__main__":
    main()

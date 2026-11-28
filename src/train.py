"""Training script for Franco-to-Arabic Seq2Seq Transliteration.

Supports:
- 3 Feature/Embedding representations: 'trainable_char', 'one_hot', 'word'
- Recurrent architectures: 'rnn', 'lstm', 'gru'
- Validation with CER, WER, and Exact Match tracking
- Automatic best checkpoint saving (evaluated by lowest CER)
- Detailed training curves logging to JSON for project report plotting
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TransliterationDataset, collate_fn
from src.metrics import compute_all_metrics
from src.models import (
    Seq2SeqDecoder,
    Seq2SeqEncoder,
    Seq2SeqModel,
    AttentionDecoder,
    AttentionEncoder,
    AttentionSeq2SeqModel,
    TransformerSeq2SeqModel,
)
from src.vocab import CharVocab, PAD_IDX, WordVocab

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def train_epoch(
    model: Seq2SeqModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip: float = 1.0,
    teacher_forcing_ratio: float = 0.5,
) -> float:
    """Runs one training epoch."""
    model.train()
    total_loss = 0.0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for src, tgt, _, _, _, _ in pbar:
        src = src.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        output = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)

        # Output: (batch_size, tgt_len, vocab_size)
        # Target: (batch_size, tgt_len)
        output_dim = output.shape[-1]
        loss = criterion(
            output[:, 1:].reshape(-1, output_dim),
            tgt[:, 1:].reshape(-1),
        )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(len(dataloader), 1)


def evaluate(
    model: Seq2SeqModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    tgt_vocab: CharVocab | WordVocab,
    device: torch.device,
    max_eval_batches: int | None = None,
) -> tuple[float, dict[str, float], list[tuple[str, str, str]]]:
    """Runs evaluation and computes Loss, CER, WER, Exact-Match."""
    model.eval()
    total_loss = 0.0
    all_preds: list[str] = []
    all_refs: list[str] = []
    sample_comparisons: list[tuple[str, str, str]] = []

    with torch.no_grad():
        for batch_idx, (src, tgt, _, _, raw_srcs, raw_tgts) in enumerate(
            tqdm(dataloader, desc="Evaluating", leave=False)
        ):
            if max_eval_batches and batch_idx >= max_eval_batches:
                break

            src = src.to(device)
            tgt = tgt.to(device)

            # Compute evaluation loss with teacher forcing = 0
            output = model(src, tgt, teacher_forcing_ratio=0.0)
            output_dim = output.shape[-1]
            loss = criterion(
                output[:, 1:].reshape(-1, output_dim),
                tgt[:, 1:].reshape(-1),
            )
            total_loss += loss.item()

            # Autoregressive generation for metric evaluation
            pred_tokens = model.generate(src, max_len=tgt.shape[1] + 20)

            for i in range(len(raw_srcs)):
                pred_text = tgt_vocab.decode_to_text(
                    pred_tokens[i].cpu().tolist()
                )
                ref_text = raw_tgts[i]
                all_preds.append(pred_text)
                all_refs.append(ref_text)

                if len(sample_comparisons) < 5:
                    sample_comparisons.append((raw_srcs[i], ref_text, pred_text))

    avg_loss = total_loss / max(len(dataloader) if not max_eval_batches else max_eval_batches, 1)
    metrics = compute_all_metrics(all_preds, all_refs)

    return avg_loss, metrics, sample_comparisons


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Franco-to-Arabic Seq2Seq Transliteration Model"
    )
    # Model Architecture
    parser.add_argument(
        "--model-type",
        choices=["seq2seq", "attention", "transformer"],
        default="transformer",
        help="Model architecture: 'seq2seq' (Model 1), 'attention' (BiLSTM+Attention), or 'transformer' (Transformer Seq2Seq).",
    )
    parser.add_argument(
        "--embedding-type",
        choices=["trainable_char", "one_hot", "word"],
        default="trainable_char",
        help="Feature representation to use.",
    )
    parser.add_argument(
        "--rnn-type",
        choices=["rnn", "lstm", "gru"],
        default="rnn",
        help="Type of recurrent cell (vanilla rnn, lstm, gru).",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=64,
        help="Embedding dimension (ignored if one_hot).",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension of RNN/LSTM.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=150,
        help="Maximum sequence length in characters.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="Number of recurrent layers.",
    )
    parser.add_argument(
        "--nhead",
        type=int,
        default=4,
        help="Number of attention heads (for Transformer).",
    )
    parser.add_argument(
        "--bidirectional",
        action="store_true",
        default=True,
        help="Use bidirectional encoder.",
    )

    # Data
    parser.add_argument(
        "--train-path",
        default="data/data_splits/train.csv",
        help="Path to training data CSV/Parquet.",
    )
    parser.add_argument(
        "--dev-path",
        default="data/data_splits/dev.csv",
        help="Path to development data CSV/Parquet.",
    )
    parser.add_argument(
        "--save-dir",
        default="checkpoints/rnn_trainable_char",
        help="Directory to save checkpoints and logs.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Cap number of training samples (useful for quick experiments).",
    )
    parser.add_argument(
        "--max-dev-samples",
        type=int,
        default=2000,
        help="Cap number of dev samples evaluated each epoch.",
    )

    # Training Hyperparameters
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate."
    )
    parser.add_argument(
        "--scheduler",
        choices=["cosine", "none"],
        default="none",
        help="Learning rate scheduler: 'cosine' or 'none'.",
    )
    parser.add_argument(
        "--teacher-forcing",
        type=float,
        default=0.5,
        help="Teacher forcing ratio.",
    )
    parser.add_argument(
        "--clip", type=float, default=1.0, help="Gradient clipping norm."
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    logger.info("Loading training data from %s...", args.train_path)
    train_df = pd.read_csv(args.train_path, nrows=args.max_train_samples)
    logger.info("Loading dev data from %s...", args.dev_path)
    dev_df = pd.read_csv(args.dev_path, nrows=args.max_dev_samples)

    # 2. Build or Load Vocabulary
    vocab_dir = save_dir / "vocab"
    vocab_dir.mkdir(exist_ok=True)
    src_vocab_path = vocab_dir / "src_vocab.json"
    tgt_vocab_path = vocab_dir / "tgt_vocab.json"

    is_word_level = args.embedding_type == "word"

    if args.resume and src_vocab_path.exists() and tgt_vocab_path.exists():
        logger.info("Loading existing vocabularies from %s...", vocab_dir)
        if is_word_level:
            src_vocab = WordVocab.load(src_vocab_path)
            tgt_vocab = WordVocab.load(tgt_vocab_path)
        else:
            src_vocab = CharVocab.load(src_vocab_path)
            tgt_vocab = CharVocab.load(tgt_vocab_path)
    else:
        if is_word_level:
            logger.info("Building word-level vocabularies...")
            src_vocab = WordVocab.build_from_texts(train_df["Franco"].dropna())
            tgt_vocab = WordVocab.build_from_texts(train_df["Egyptian"].dropna())
        else:
            logger.info("Building character-level vocabularies...")
            src_vocab = CharVocab.build_from_texts(train_df["Franco"].dropna())
            tgt_vocab = CharVocab.build_from_texts(train_df["Egyptian"].dropna())

        src_vocab.save(src_vocab_path)
        tgt_vocab.save(tgt_vocab_path)
    logger.info(
        "Vocabularies built: Source Vocab = %d tokens, Target Vocab = %d tokens",
        len(src_vocab),
        len(tgt_vocab),
    )

    # 3. Create Datasets & DataLoaders
    train_dataset = TransliterationDataset.from_dataframe(
        train_df,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        split_lines=True,
        max_src_len=args.max_seq_len,
        max_tgt_len=args.max_seq_len,
    )
    dev_dataset = TransliterationDataset.from_dataframe(
        dev_df,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        split_lines=True,
        max_src_len=args.max_seq_len,
        max_tgt_len=args.max_seq_len,
    )
    logger.info(
        "Prepared datasets: %d train sentence pairs, %d dev sentence pairs",
        len(train_dataset),
        len(dev_dataset),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    # 4. Instantiate Model
    if args.model_type == "transformer":
        model = TransformerSeq2SeqModel(
            input_vocab_size=len(src_vocab),
            output_vocab_size=len(tgt_vocab),
            d_model=args.hidden_dim,
            nhead=args.nhead,
            num_encoder_layers=args.num_layers,
            num_decoder_layers=args.num_layers,
            dim_feedforward=args.hidden_dim * 4,
            dropout=0.1,
            device=device,
        )
        model_name = f"Transformer-Seq2Seq [{args.num_layers}L-{args.hidden_dim}D] + Positional Encoding"
    elif args.model_type == "attention":
        encoder = AttentionEncoder(
            input_vocab_size=len(src_vocab),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            embedding_type=args.embedding_type,
        )
        decoder = AttentionDecoder(
            output_vocab_size=len(tgt_vocab),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            encoder_hidden_dim=args.hidden_dim * 2,
        )
        model = AttentionSeq2SeqModel(encoder, decoder, device=device)
        model_name = f"BiLSTM-Attention + {args.embedding_type}"
    else:
        encoder = Seq2SeqEncoder(
            input_vocab_size=len(src_vocab),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            bidirectional=args.bidirectional,
            embedding_type=args.embedding_type,
            rnn_type=args.rnn_type,
        )
        decoder = Seq2SeqDecoder(
            output_vocab_size=len(tgt_vocab),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            rnn_type=args.rnn_type,
        )
        model = Seq2SeqModel(encoder, decoder, device=device)
        model_name = f"Seq2Seq [{args.rnn_type.upper()}] + {args.embedding_type}"

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Initialized %s with %s trainable parameters", model_name, f"{total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    # 5. Resume from Checkpoint or Initialize Training Loop
    start_epoch = 1
    best_cer = float("inf")
    history = []

    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            logger.info("Resuming training from checkpoint: %s", resume_path)
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_cer = ckpt.get("cer", float("inf"))

            # Load previous history records if available
            hist_file = resume_path.parent / "history.json"
            if hist_file.exists():
                try:
                    with open(hist_file, "r", encoding="utf-8") as f:
                        history = json.load(f)
                    logger.info("Loaded previous history with %d epochs.", len(history))
                except Exception as e:
                    logger.warning("Failed to load previous history: %s", e)

            logger.info("Successfully resumed from Epoch %d with best CER: %.4f", start_epoch, best_cer)
        else:
            logger.warning("Checkpoint %s does not exist! Starting from scratch.", resume_path)

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 0.05,
            last_epoch=start_epoch - 1 if start_epoch > 1 else -1,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info("Epoch %d/%d starting (LR: %.6f)...", epoch, args.epochs, current_lr)

        train_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            clip=args.clip,
            teacher_forcing_ratio=args.teacher_forcing,
        )

        if scheduler is not None:
            scheduler.step()

        val_loss, val_metrics, samples = evaluate(
            model=model,
            dataloader=dev_loader,
            criterion=criterion,
            tgt_vocab=tgt_vocab,
            device=device,
        )

        elapsed = time.time() - start_time
        logger.info(
            "Epoch %d [%.1fs] | Train Loss: %.4f | Val Loss: %.4f | CER: %.4f | WER: %.4f | Exact-Match: %.4f",
            epoch,
            elapsed,
            train_loss,
            val_loss,
            val_metrics["cer"],
            val_metrics["wer"],
            val_metrics["exact_match"],
        )

        # Print qualitative sample predictions
        logger.info("Sample Translations:")
        for idx, (f, tgt, pred) in enumerate(samples[:2], 1):
            logger.info("  Sample %d: Franco:   %s", idx, repr(f[:60]))
            logger.info("             Target:   %s", repr(tgt[:60]))
            logger.info("             Predicted:%s", repr(pred[:60]))

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "cer": val_metrics["cer"],
            "wer": val_metrics["wer"],
            "exact_match": val_metrics["exact_match"],
            "time_sec": elapsed,
        }
        history.append(epoch_record)

        # Save checkpoint if lowest CER (official competition ranking metric)
        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "cer": best_cer,
                    "args": vars(args),
                },
                save_dir / "best_model.pt",
            )
            logger.info("Saved new best model checkpoint with CER: %.4f", best_cer)

        # Update history JSON
        with open(save_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    logger.info("Training complete! Best validation CER: %.4f", best_cer)


if __name__ == "__main__":
    main()

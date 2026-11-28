"""Inference and Test-Set Submission Script for Franco-to-Arabic Transliteration.

Takes a test CSV (e.g. with 'ID' and 'Franco' columns) or raw text file, applies
sanitization and lowercasing, performs batched autoregressive transliteration with
the champion Transformer model, and outputs a formatted submission CSV or text file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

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
from src.vocab import CharVocab, PAD_IDX, WordVocab

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = Path("checkpoints/transformer_300k_20ep/best_model.pt")
DEFAULT_VOCAB_DIR = Path("checkpoints/transformer_300k_20ep/vocab")


def load_model_and_vocabs(
    checkpoint_path: Path, vocab_dir: Path, device: torch.device
) -> tuple[torch.nn.Module, CharVocab | WordVocab, CharVocab | WordVocab, dict]:
    """Loads checkpoint weights, vocabularies, and model metadata."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    model_type = args.get("model_type", "transformer")
    embedding_type = args.get("embedding_type", "trainable_char")
    embed_dim = args.get("embed_dim", 64)
    hidden_dim = args.get("hidden_dim", 256)
    num_layers = args.get("num_layers", 4)
    nhead = args.get("nhead", 8)

    src_vocab_path = vocab_dir / "src_vocab.json"
    tgt_vocab_path = vocab_dir / "tgt_vocab.json"

    if embedding_type == "word":
        src_vocab = WordVocab.load(src_vocab_path)
        tgt_vocab = WordVocab.load(tgt_vocab_path)
    else:
        src_vocab = CharVocab.load(src_vocab_path)
        tgt_vocab = CharVocab.load(tgt_vocab_path)

    if model_type == "transformer":
        model = TransformerSeq2SeqModel(
            input_vocab_size=len(src_vocab),
            output_vocab_size=len(tgt_vocab),
            d_model=hidden_dim,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            device=device,
        )
    elif model_type == "attention":
        encoder = AttentionEncoder(
            input_vocab_size=len(src_vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            embedding_type=embedding_type,
        )
        decoder = AttentionDecoder(
            output_vocab_size=len(tgt_vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            encoder_hidden_dim=hidden_dim * 2,
        )
        model = AttentionSeq2SeqModel(encoder, decoder, device=device)
    else:
        encoder = Seq2SeqEncoder(
            input_vocab_size=len(src_vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            embedding_type=embedding_type,
            rnn_type=args.get("rnn_type", "gru"),
        )
        decoder = Seq2SeqDecoder(
            output_vocab_size=len(tgt_vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rnn_type=args.get("rnn_type", "gru"),
        )
        model = Seq2SeqModel(encoder, decoder, device=device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info("Loaded %s checkpoint from %s (Epoch %s)", model_type, checkpoint_path, ckpt.get("epoch"))
    return model, src_vocab, tgt_vocab, args


def batch_transliterate(
    texts: list[str],
    model: torch.nn.Module,
    src_vocab: CharVocab | WordVocab,
    tgt_vocab: CharVocab | WordVocab,
    device: torch.device,
    batch_size: int = 64,
) -> list[str]:
    """Transliterates a list of strings in batches."""
    results: list[str] = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Transliterating"):
        batch_raw = texts[i : i + batch_size]
        batch_seqs = []
        clean_batch = []

        for text in batch_raw:
            text_str = str(text) if pd.notna(text) else ""
            cleaned = clean_franco(text_str).lower() if text_str else ""
            clean_batch.append(cleaned)
            if cleaned:
                if hasattr(src_vocab, "encode_text"):
                    token_ids = src_vocab.encode_text(cleaned, add_sos=False, add_eos=True)
                else:
                    token_ids = src_vocab.encode(list(cleaned), add_sos=False, add_eos=True)
            else:
                token_ids = [src_vocab.unk_idx, src_vocab.eos_idx]
            batch_seqs.append(torch.tensor(token_ids, dtype=torch.long))

        padded_src = pad_sequence(batch_seqs, batch_first=True, padding_value=PAD_IDX).to(device)

        with torch.no_grad():
            max_len = int(padded_src.shape[1] * 1.5) + 15
            pred_tokens = model.generate(padded_src, max_len=max_len)

        for b_idx in range(len(batch_raw)):
            if not clean_batch[b_idx]:
                results.append("")
                continue

            token_list = pred_tokens[b_idx].cpu().tolist()
            if hasattr(tgt_vocab, "decode_to_text"):
                pred_str = tgt_vocab.decode_to_text(token_list)
            else:
                pred_str = "".join(tgt_vocab.decode(token_list))
            results.append(pred_str)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Transliterate Franco test sets to Egyptian Arabic.")
    parser.add_argument("--input", "-i", required=True, help="Input CSV or text file path.")
    parser.add_argument("--output", "-o", default="submission.csv", help="Output CSV or text file path.")
    parser.add_argument("--checkpoint", "-c", default=str(DEFAULT_CHECKPOINT), help="Model checkpoint path.")
    parser.add_argument("--vocab-dir", default=str(DEFAULT_VOCAB_DIR), help="Vocabularies directory.")
    parser.add_argument("--franco-col", default="Franco", help="Franco column name in CSV.")
    parser.add_argument("--id-col", default=None, help="ID column name in CSV (optional).")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model, src_vocab, tgt_vocab, _ = load_model_and_vocabs(
        checkpoint_path=Path(args.checkpoint),
        vocab_dir=Path(args.vocab_dir),
        device=device,
    )

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
        logger.info("Loaded CSV with %d rows.", len(df))

        franco_col = args.franco_col
        if franco_col not in df.columns:
            # Fallback search
            for col in df.columns:
                if "franco" in col.lower() or "input" in col.lower() or "text" in col.lower():
                    franco_col = col
                    break
        logger.info("Using Franco column: '%s'", franco_col)

        raw_texts = df[franco_col].fillna("").astype(str).tolist()
        predictions = batch_transliterate(
            raw_texts, model=model, src_vocab=src_vocab, tgt_vocab=tgt_vocab, device=device, batch_size=args.batch_size
        )

        out_df = pd.DataFrame()
        # Preserve ID column if present
        id_col = args.id_col
        if not id_col:
            for c in ["ID", "Id", "id", "sample_id", "Index"]:
                if c in df.columns:
                    id_col = c
                    break
        if id_col and id_col in df.columns:
            out_df[id_col] = df[id_col]

        out_df["Franco"] = raw_texts
        out_df["Egyptian"] = predictions
        out_df.to_csv(output_path, index=False)
        logger.info("Saved %d predictions to %s", len(out_df), output_path)

    else:
        # Plain text line-by-line
        with open(input_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f]

        logger.info("Loaded %d lines from text file.", len(lines))
        predictions = batch_transliterate(
            lines, model=model, src_vocab=src_vocab, tgt_vocab=tgt_vocab, device=device, batch_size=args.batch_size
        )

        with open(output_path, "w", encoding="utf-8") as f:
            for p in predictions:
                f.write(p + "\n")
        logger.info("Saved %d transliterated lines to %s", len(predictions), output_path)


if __name__ == "__main__":
    main()

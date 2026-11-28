"""Prepare high-quality clean sentence pairs for Franco-to-Arabic transliteration.

Cleaning Pipeline:
1. Multi-line newline unpacking (splits matching sentences into 1-to-1 pairs).
2. Drops mismatched multi-line paragraphs to prevent desynchronization.
3. Lowercases Franco text to halve vocabulary space and eliminate arbitrary case variance.
4. Strips non-Latin foreign characters (emojis, Chinese, Cyrillic, stray Arabic) from Franco.
5. Preserves all Arabizi numerals (2, 3, 5, 7, etc.) and character elongations (yaaaaa -> يااااا).
6. Preserves Hamzas (أ, إ, آ, ء, ئ, ؤ) while stripping tatweel (ـ) and variable tashkeel.
7. Length-ratio filter: strictly 0.6 <= len(Franco) / len(Egyptian) <= 2.2.
8. Length bounds: 4 <= len <= 200 characters.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.sanitization import clean_arabic, clean_franco

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


def process_dataset(
    input_path: Path,
    output_path: Path,
    max_target_pairs: int,
    chunk_size: int = 10000,
) -> int:
    logger.info("Processing %s -> %s (Target: %d pairs)...", input_path.name, output_path.name, max_target_pairs)

    pairs: list[dict[str, str]] = []

    for chunk_idx, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size)):
        for _, row in chunk.iterrows():
            f = str(row["Franco"]) if pd.notna(row["Franco"]) else ""
            e = str(row["Egyptian"]) if pd.notna(row["Egyptian"]) else ""

            if not f.strip() or not e.strip():
                continue

            # Check for newlines
            if "\n" in f or "\n" in e:
                f_lines = [l.strip() for l in f.split("\n") if l.strip()]
                e_lines = [l.strip() for l in e.split("\n") if l.strip()]

                # Only unpack if line counts match exactly
                if len(f_lines) == len(e_lines) and len(f_lines) > 0:
                    for fl, el in zip(f_lines, e_lines):
                        if "http" in fl.lower() or "http" in el or "www." in fl.lower() or "www." in el:
                            continue

                        fl_clean = clean_franco(fl).lower().strip()
                        el_clean = clean_arabic(el, strip_tashkeel=True).strip()

                        if 4 <= len(fl_clean) <= 200 and 4 <= len(el_clean) <= 200:
                            if re.search(r"[a-z0-9]", fl_clean) and re.search(r"[\u0621-\u064a\u067e\u0686\u06a4\u06af]", el_clean):
                                ratio = len(fl_clean) / len(el_clean)
                                if 0.6 <= ratio <= 2.2:
                                    pairs.append({"Franco": fl_clean, "Egyptian": el_clean})
                                    if len(pairs) >= max_target_pairs:
                                        break
                # Else: mismatched multi-line text is safely discarded
            else:
                if "http" in f.lower() or "http" in e or "www." in f.lower() or "www." in e:
                    continue

                fl_clean = clean_franco(f).lower().strip()
                el_clean = clean_arabic(e, strip_tashkeel=True).strip()

                if 4 <= len(fl_clean) <= 200 and 4 <= len(el_clean) <= 200:
                    if re.search(r"[a-z0-9]", fl_clean) and re.search(r"[\u0621-\u064a\u067e\u0686\u06a4\u06af]", el_clean):
                        ratio = len(fl_clean) / len(el_clean)
                        if 0.6 <= ratio <= 2.2:
                            pairs.append({"Franco": fl_clean, "Egyptian": el_clean})
                            if len(pairs) >= max_target_pairs:
                                break

            if len(pairs) >= max_target_pairs:
                break

        logger.info("Chunk %d processed. Total extracted clean pairs: %d", chunk_idx + 1, len(pairs))
        if len(pairs) >= max_target_pairs:
            break

    df_out = pd.DataFrame(pairs[:max_target_pairs])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    logger.info("Saved %d clean pairs to %s", len(df_out), output_path)
    return len(df_out)


def main() -> None:
    train_raw = ROOT / "data/custom_splits/train.csv"
    dev_raw = ROOT / "data/custom_splits/dev.csv"

    train_out = ROOT / "data/custom_splits/train_sentences_300k.csv"
    dev_out = ROOT / "data/custom_splits/dev_sentences_clean.csv"

    # 1. Process Train (300,000 clean pairs)
    process_dataset(train_raw, train_out, max_target_pairs=300000)

    # 2. Process Dev (10,000 clean pairs)
    process_dataset(dev_raw, dev_out, max_target_pairs=10000)

    logger.info("Dataset preparation complete!")


if __name__ == "__main__":
    main()

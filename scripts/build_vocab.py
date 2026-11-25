"""Build Franco and Egyptian char vocabs from the train segments only.

Usage: python scripts/build_vocab.py [--config configs/data.yaml]
Writes data/processed/vocab_franco.json and vocab_egyptian.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vocab import CharVocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out_dir = ROOT / cfg["out_dir"]
    min_freq = cfg.get("min_char_freq", 20)

    t0 = time.time()
    counts = {"franco": Counter(), "egyptian": Counter()}
    pf = pq.ParquetFile(out_dir / "train_segments.parquet")
    for batch in pf.iter_batches(batch_size=200_000, columns=["franco", "egyptian"]):
        for side in counts:
            counts[side].update("".join(batch.column(side).to_pylist()))
    for side, c in counts.items():
        v = CharVocab.build(c, min_freq)
        v.save(out_dir / f"vocab_{side}.json")
        rare = [ch for ch, n in c.most_common() if n < min_freq]
        print(f"{side}: {len(c)} distinct chars, {len(v)} in vocab (incl. 4 specials, min_freq={min_freq}), "
              f"unk rate {v.unk_rate():.2e}")
        print(f"  top: {''.join(ch for ch, _ in c.most_common(80))!r}")
        print(f"  examples mapped to <unk>: {''.join(rare[:60])!r}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

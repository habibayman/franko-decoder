# Egyptian Arabizi to Arabic Transliteration

Character-level neural transliteration from Egyptian Franco/Arabizi into Egyptian Arabic script. Everything is trained from scratch on `dataset.csv`, with no pretrained weights and no external data.

Best held-out result on unseen documents (`H3`, 3,000 lines from 1,578 unseen docs): **`2.974%` raw CER** (`2.669%` folded CER, `7.77%` WER, `40.17%` exact match).

## How It Works

Documents are normalized (`NFKC`, stripped bidi/tatweel, clitic hyphens like `el-kitab` joined, case/digits/apostrophes preserved) and split at sentence boundaries into chunks of at most 340 characters.

We train four character-level `TransformerV2` encoder-decoders (pre-RMSNorm, RoPE, SwiGLU, tied target embeddings) in two sizes and both decoding directions:

- **78.6M L2R & R2L** (`transformer_v2_80m`: `d=640`, 10 heads, FF `1792`, 10 enc + 4 dec)
- **46.5M L2R & R2L** (`transformer_v2_48m`: `d=512`, 8 heads, FF `1536`, 8 enc + 4 dec)

At inference, the two L2R models generate beam-5 candidates and the two R2L models add greedy candidates (~7.8 unique candidates per chunk). All four models score every candidate with exact sequence log-probability (`mean_logp * (len + 1)`), and we pick the candidate with lowest expected Levenshtein distance (**Minimum Bayes Risk**) under equal model weights. A length guard catches rare collapsed (`< 0.60x`) or looping (`> 1.05x`) outputs on chunks `>= 40` chars by falling back to the top-scoring candidate in `[0.65, 1.00]`.

## Key Results

| Model / Change | Held-Out `H3` CER | Pooled Dev CER |
|---|---:|---:|
| 78.6M L2R alone (`beam=5`) | `3.280%` | `2.995%` |
| 78.6M L2R + R2L pair | `3.120%` | `2.866%` |
| Initial 4-model MBR (`78M + 46M`, L2R + R2L) | `3.086%` | `2.860%` |
| + Warm restarts (80M L2R, 80M R2L) | `3.021%` | `2.790%` |
| + Warm restarts on all 4 models + round-2 80M R2L | **`2.974%`** | **`2.740%`** |

Things we tried that did not beat this setup (so we left them out): GBDT reranker (25 features + CTC + LM), noisy-channel Arabic to Franco rescorer, subword/BPE targets, checkpoint averaging, R2L n-best expansion, and rule-based Arabic orthography folding (stripping diacritics, folding `ي -> ى`, or flipping `اً -> ًا`).

## Setup

```bash
uv sync
# Optional: MLflow tracking
uv sync --extra tracking
```

## Usage

**1. Prepare data**

```bash
uv run python src/prepare_data.py --input dataset.csv --out data --test-format
```

**2. Train and continue**

```bash
# Train 78.6M L2R from scratch (add --reverse-tgt for R2L, or use transformer_v2_48m for 46.5M)
uv run python src/train_model.py \
  --train data/train.jsonl --dev data/dev.jsonl \
  --model transformer_v2_80m --out runs/80m_l2r \
  --minutes 300 --max-tokens 32000 --grad-accum 2 \
  --lr 3.5e-4 --drop 0.08 --label-smoothing 0.05 --bf16 --seed 101

# Warm-restart continuation
uv run python src/train_model.py \
  --init runs/80m_l2r/model.pt \
  --train data/train.jsonl --dev data/dev.jsonl \
  --out runs/80m_l2r_cont \
  --minutes 150 --max-tokens 32000 --grad-accum 2 \
  --lr 1.0e-4 --drop 0.05 --label-smoothing 0.02 --bf16 --seed 201
```

**3. Predict**

By default `predict.py` loads one model on GPU at a time (`low_vram=True`), so the 4-model ensemble fits on an 8 GB GPU. Pass `--keep-loaded` on larger GPUs.

```bash
# Single string
uv run python src/predict.py \
  --l2r runs/80m_l2r_cont/model.pt runs/46m_l2r_cont/model.pt \
  --r2l runs/80m_r2l_cont2/model.pt runs/46m_r2l_cont/model.pt \
  --bf16 --text "Ya gama3a elnaharda kan yom gameel awy!"

# Batch CSV inference (expects ID, Franco columns)
uv run python src/predict.py \
  --l2r runs/80m_l2r_cont/model.pt runs/46m_l2r_cont/model.pt \
  --r2l runs/80m_r2l_cont2/model.pt runs/46m_r2l_cont/model.pt \
  --beam 5 --max-len 340 --max-tokens 128000 --bf16 \
  --input input.csv --output predictions.csv
```

**4. Interactive Demo**

```bash
uv run python src/demo.py \
  --l2r final_models/transformer_80m_l2r.pt final_models/transformer_46m_l2r.pt \
  --r2l final_models/transformer_80m_r2l.pt final_models/transformer_46m_r2l.pt
```

## Layout

- `src/preprocess.py`, `src/prepare_data.py`: normalization, chunking, dataset splits
- `src/models.py`, `src/vocab.py`, `src/train_model.py`: `TransformerV2` (`18M`/`46M`/`47M`/`78M`), CTC, and training loop
- `src/scoring.py`, `src/mbr.py`, `src/pipeline.py`, `src/predict.py`, `src/demo.py`: decoding, cross-scoring, MBR + length guard, CLI, and Gradio demo
- `configs/final_4model_mbr.yaml`: hyperparameters for the final 4-model run
- `infra/mlflow/`: optional self-hosted MLflow Docker setup

# Egyptian Arabizi (Franco) to Egyptian Arabic Transliteration — Project Report Draft

> **Note:** Structured directly around the required sections in [NLP-Project-F26.pdf](file:///mnt/omar/projects/nlp_proj/NLP-Project-F26.pdf) (Pages 3–4). All experiments use **only** the provided `dataset.csv` (`542,947` pairs) with zero external datasets and zero pretrained weights. Every model run links directly to its logged MLflow entry.

---

## 1. Project Pipeline & Overview of Phases

Our end-to-end transliteration pipeline consists of four phases:

1. **Data Auditing, Preprocessing & Leak-Free Splitting:** Profile all `542,947` raw multi-paragraph documents, filter out off-domain noise matching the hidden test-set specification, apply Bayes-optimal target digit normalization on training data only, construct a strictly document-disjoint `3,000`-doc development set (`v2_pure`), and apply lossless chunking (`max_chunk_chars=400`) to prevent long-line truncation.
2. **Feature Extraction & Tokenization Study:** Systematically compare **three** representations — **BPE-4k**, **Unigram-2k**, and **Character-level** (`203` tokens including tashkeel) — isolating tokenization while holding architecture and data fixed.
3. **Controlled Model Building & Ensembling:** Progress one variable at a time across **two distinct model families**:
   - **Seq2Seq Transformers:** Vanilla Transformer (`V1`) → Modernized Encoder-Heavy Transformer (`V2`: RoPE, SwiGLU, RMSNorm, KV-cache) → Scaling (`8M → 18M → 42.8M`) → Bidirectional **R2L** (End-to-Start, `42.8M`).
   - **Recurrent Non-Autoregressive Model:** 3-layer **BiLSTM-CTC** (`6.4M`) acting as a monotonic alignment & repetition-loop guard.
   - **Learned Ensemble:** 43-feature **GBDT Reranker** (`HistGradientBoostingRegressor`) trained on document-disjoint dev splits to select the lowest-regret candidate from `(42.8M L2R beam=4 + 42.8M R2L beam=4 + 6.4M BiLSTM-CTC greedy)`.
4. **Evaluation, Error Analysis & Test Inference:** Score all models on the exact same `3,000` pure dev documents (`4.63M` raw chars / `806k` words) using **CER** (primary, raw with tashkeel + stripped), **WER**, and **Exact-Match**, quantify the dataset noise floor, and run the champion ensemble on the hidden test set via `scripts/decode_ensemble.py`.

---

## 2. Data Preprocessing & Feature Extraction

### 2.1 Test-Set Assumptions & EDA Findings
A full scan of `dataset.csv` (`542,947` documents; mean `2,310` Franco chars / `368` words, `p99 = 5,015`, max `6,805` chars) revealed that the raw dataset consists of multi-paragraph documents containing substantial noise that violates the hidden test-set specification (**pure Franco/Latin input → pure Egyptian Arabic output**, with zero Arabic in input and zero Latin in output):

| Noise Category (Raw `dataset.csv`: `542,947` Docs) | Count | Share | Action Taken |
| :--- | ---: | ---: | :--- |
| Newline / paragraph count mismatch (`Franco` vs. `Egyptian`) | `60,756` | `11.19%` | **Dropped completely** (cannot align lines) |
| Mostly-Arabic `Franco` input (`>80%` Arabic) | `18,330` | `3.38%` | **Dropped completely** |
| Empty rows (`12`) / duplicate `Franco` (`15`) | `27` | `0.005%` | **Dropped completely** |
| Line contains Arabic letters in `Franco` | `89,774` lines | — | **Line dropped** from training |
| Line contains Latin `[A-Za-z]` in `Egyptian` (e.g. raw English words/brands) | `384,684` lines | — | **Line dropped** from training |
| Extreme length mismatch (`char_ratio` / `word_ratio` outliers) | `91,332` lines | — | **Line dropped** from training |
| Non-Latin/Arabic scripts (`2,271`), URLs (`39`), no-Latin src (`2,411`), no-Arabic tgt (`146`) | `4,867` lines | — | **Line dropped** from training |
| Long-line (`>=40` chars) exact overlaps with dev set | `157` lines | — | **Line dropped** (leakage prevention) |

**What we deliberately preserved (NOT stripped):**
- **Arabizi numerals (`2, 3, 5, 7, 8, 9`)**, punctuation, and **original Latin casing** (casing disambiguates proper nouns and acronyms).
- **Arabic tashkeel / diacritics (`ً ٌ ٍ َ ُ ِ ّ ْ`):** Present in `82.47%` of raw dev docs (`0.237%` of all characters; `76.7%` is tanwin fath `ً`). Dropping tashkeel during training incurred a `+0.23%` raw CER (`+1.11%` WER) penalty on raw evaluation, so all final models train with `--keep-tashkeel`.
- **Source normalization:** Unicode NFKC, strip BOM/zero-width/bidi control characters, unify curly apostrophes and Arabic punctuation (`، → ,`, `؟ → ?`) on the Franco side.

### 2.2 Bayes-Optimal Digit Normalization (Machine Intelligence Connection)
Across `1,393,899` aligned training lines containing standalone numerals, the target Arabic script exhibits inconsistent digit formatting:

| Target Digit Convention | Lines | Share of Numbered Lines |
| :--- | ---: | ---: |
| **Western digits (`0-9`)** (`721,657` all-Western + `144,402` Western + spelled) | **`866,059`** | **`62.13%`** |
| **Eastern Arabic digits (`٠-٩`)** (`102,973` all-Eastern + `22,523` Eastern + spelled) | `125,496` | `9.00%` |
| Mixed Western & Eastern in the same line | `2,178` | `0.16%` |
| Spelled out in Arabic words / dropped | `400,166` | `28.71%` |

Among numeric digit outputs, Western vs. Eastern occurs at an **`87.3%` vs. `12.7%`** (~`6.9 : 1`) ratio with no predictable conditioning signal in the Franco input. From Bayesian decision theory (Machine Intelligence), under 0-1 / edit-distance loss when $P(\text{Western} \mid x) \gg P(\text{Eastern} \mid x)$ with no discriminating feature in $x$, the **Bayes-optimal decision rule** is to always predict the majority class (`0-9`). We therefore apply `٠-٩ → 0-9` normalization (`--normalize-train-digits`) strictly on **training targets**, while leaving development targets completely unmodified for honest evaluation.

### 2.3 Leak-Free Development Split (`v2_pure`) & Lossless Chunking
- **Split construction:** From `259,566` spotless pure-script documents, we length-stratified sampled **`3,000` dev documents** (`24,538` aligned lines, `4.63M` raw chars, `805,969` words) and **`500` fast-dev documents** for periodic training evaluation. The remaining `460,834` line-matched documents yielded **`4,000,206` pure training lines** with **0 document overlap** and **0 long-line (`>=40` chars) overlap** with dev.
- **Lossless long-line chunking:** Early `v1` decoding truncated lines at `384` tokens, which accounted for `50.4%` of `v1` character errors. Splitting lines `> 400` chars at punctuation/whitespace boundaries (`max_chunk_chars=400`, `max_seq_len=512`) and rejoining losslessly (`rejoin_doc_from_chunks`) eliminated truncation completely and accelerated decoding ~2.8×.

### 2.4 Feature Extraction (3 Representations Compared)
We evaluated **three** trainable embedding/tokenization representations:
1. **BPE-4k (`sp_bpe_4k`, SentencePiece BPE, 4,000 subwords)** — baseline representation.
2. **Unigram-2k (`sp_unigram_2k`, SentencePiece Unigram LM, 2,000 subwords)** — cleaner probabilistic subword segmentation.
3. **Character-level (`char_vocab.json`, 198 chars stripped / 203 chars with tashkeel)** — zero out-of-vocabulary fragmentation.

**Why Character-Level Outperformed Subword Representations:** Controlled head-to-head comparisons (Section 4) show Character-level beat Unigram-2k at **both** `small` (`3.89%` vs. `4.17%` CER) and `medium` (`3.15%` vs. `3.63%` CER) scales with *fewer* parameters. Arabizi has no standardized orthography (`3ashan / 3shan / ashan`), so subword merges fragment spelling variants inconsistently across rare Egyptian words and proper names, whereas character-level embeddings learn direct grapheme-to-phoneme mappings smoothly.

---

## 3. Model Architectures, Training Procedures & Scaling

We deliberately changed **one variable at a time** so every gain is cleanly attributable:

### 3.1 Model Families
1. **Vanilla Seq2Seq Transformer (`transformer` V1):** Standard sinusoidal positional encodings, Post-LN / LayerNorm, ReLU FFN, symmetric encoder/decoder (`6.8M` small / `39.8M` base).
2. **Modernized Encoder-Heavy Transformer (`transformer_v2`):**
   - **RoPE** (Rotary Positional Embeddings) for relative position generalization across varying lengths.
   - **SwiGLU** gated feed-forward networks (`~2.75× d_model`).
   - **RMSNorm** (pre-norm) for training stability.
   - **Encoder-heavy depth ratio** (`6e/3d` for `small`/`medium`; `8e/4d` for `base` `42.8M`) — transliteration requires deep bidirectional Franco disambiguation and fast autoregressive decoding, accelerated by incremental **self-KV + precomputed cross-KV caching**.
   - Trained in both **L2R** (standard start-to-end) and **R2L** (end-to-start via `--reverse-target`, reversing inner target token IDs between `<bos>` and `<eos>`).
3. **BiLSTM-CTC (`bilstm_ctc`, 2nd Model Family — `6.36M` params):**
   - `128`-dim char embedding → 3-layer bidirectional LSTM (`hid=320`, `dropout=0.2`) → `2×` temporal upsampling linear head (`203` vocab, blank=`PAD`) trained with `F.ctc_loss`.
   - Non-autoregressive and strictly **monotonic** (~0.4 ms/line): cannot enter autoregressive repetition loops (e.g., elongated words like `yaaaaaah`) or drift into MSA paraphrases.
4. **Learned 3-Judge GBDT Reranker (`HistGradientBoostingRegressor`):**
   - Generates deduplicated candidates from `42.8M` L2R (`beam=4`), `42.8M` R2L (`beam=4`), and `6.4M` BiLSTM-CTC (greedy).
   - Cross-scores every candidate via single-pass teacher forcing (L2R forward log-prob, R2L reversed log-prob) and CTC forward-backward alignment log-likelihood.
   - Extracts **43 within-line relative features** (per-char & sequence log-prob gaps, softmax posteriors & top-1/top-2 margins, L2R-vs-R2L and Transformer-vs-CTC disagreements, soft-MBR pairwise edit consensus, generator agreement counts, repetition-run / tanween / length-ratio guards).
   - Predicts per-candidate **regret** (`Levenshtein(cand, ref) - min_cand Levenshtein(cand, ref)`) trained strictly on document-disjoint splits (`21,810` exact-aligned `<=400c` dev lines) using document-grouped CV minimizing corpus CER.

### 3.2 Training Procedure & Generalization (Underfitting vs. Overfitting)
- **Optimization:** AdamW (`betas=(0.9, 0.98)`, `weight_decay=0.01`), cosine LR schedule with linear warmup (`2,000–3,000` steps), FP16 mixed precision, dynamic length-bucketed token batching (`32,768` effective tokens/step), `75,000` steps (~`1.7` epochs over `4.0M` lines), label smoothing `0.05` (Transformers) / `F.ctc_loss` (BiLSTM-CTC).
- **No Overfitting (Slight Underfitting Regime):** At `42.8M` parameters over `~640M` training characters (~`15` tokens/param), **both** training loss and dev CER decreased monotonically through step `75,000` (e.g., `42.8M` L2R greedy dev CER: `3.46%` @ 65k → `3.396%` @ 72.5k → `3.359%` @ 75k; `42.8M` R2L: `3.289%` @ 72.5k → `3.282%` @ 75k). Neither model overfit, confirming capacity scaling was data-supported.

---

## 4. Evaluation & Error Analysis

### 4.1 Controlled Experimental Progression (All 3,000 `v2_pure` Dev Docs)

| Stage / Isolated Change | MLflow Run | Params | **Raw CER (w/ tashkeel)** | **Stripped CER** | WER | Exact Match (Doc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`v1`, no chunk, V1, BPE-4k) | [`og_transV1_vanilla_39.8M_bpe4k_v1`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/11c6e1ee2bc94f03b6c34eacfdea5c40) | 39.8M | — | 6.18% | 12.80% | 0.10% |
| Clean `v2_pure` + chunking + Unigram-2k (V1) | [`og_transV1_vanilla_6.8M_uni2k_pure`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/54e5bc1d29614d3ebdd53ced7245fd09) | 6.83M | — | 4.61% | 13.14% | 0.03% |
| **Arch only:** V1 → V2 (RoPE/SwiGLU/RMSNorm) | [`og_transV2_rope_swiglu_8.5M_uni2k_pure`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/4d5e1b3e9d3e4a78a81f12eb1abc1709) | 8.53M | — | 4.17% | 11.68% | 0.03% |
| **Tokenization only:** Unigram-2k → **Char** (`small`) | [`og_transV2_rope_swiglu_8.1M_char_pure`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/6337720ce88a40f5bd7238626e18bed6) | 8.07M | — | 3.89% | 10.84% | 0.13% |
| **Scale (`medium`):** Unigram-2k | [`og_transV2_rope_swiglu_18.5M_uni2k_pure`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/986ba013a67c4292adec766b63e4a78a) | 18.47M | — | 3.63% | 9.94% | 0.17% |
| **Scale (`medium`):** Char (`chunk=400`, no tashkeel) | [`og_transV2_rope_swiglu_17.8M_char_pure`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/224d764bb178498d8b777afbe32bb251) | 17.78M | ~3.38% | 3.15% | 8.58% *(str)* | 0.37% |
| **Scale (`base`) + Tashkeel:** L2R Char | [`og_transV2_rope_swiglu_42.8M_char_pure_tashkeel`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/eb6c3953d182483593e8afc14e8c92d7) | 42.85M | **3.254%** | **3.124%** | 8.90% / 8.51% | 0.37% *(str)* |
| **R2L (`medium`):** End-to-Start Char + Tashkeel | [`og_transV2_rope_swiglu_17.8M_char_pure_tashkeel_r2l`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/20f3628fbc8d4c5abe60fc147a176057) | 17.78M | 3.587% | 3.449% | 9.81% / 9.42% | 0.23% |
| **R2L (`base`):** Peer End-to-Start Char + Tashkeel | [`og_transV2_rope_swiglu_42.8M_char_pure_tashkeel_r2l`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/c0b054e30662409990f671bf93ae3a9f) | 42.85M | **3.296%** | **3.160%** | 8.94% / 8.55% | 0.23% |
| **2nd Family:** BiLSTM-CTC (`3L hid=320 UP=2`) | [`og_bilstm_ctc_6.4M_char_pure_tashkeel`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/d8e92d84e3e24a5dac29fbb8e3e0b414) | 6.36M | 3.845% | 3.710% | 11.78% / 11.36% | 0.07% |
| **Ensemble v1:** `42.8M` L2R + `17.8M` R2L + CTC + GBDT | [`og_ensemble_bidir_l2r42.8M_r2l17.8M_ctc6.4M_gbdt`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/f10cbf20247e4453806eec51a6515c64) | 67.0M | 3.218% *(2.957% ho1k)* | 3.087% | 8.90% / 8.51% | — |
| **CHAMPION:** `42.8M` L2R + `42.8M` R2L + CTC + GBDT `(4,4)` | [`og_ensemble_bidir_l2r42.8M_r2l42.8M_ctc6.4M_gbdt`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/10f9890339b44ef28f669612c4bb0ff0) | 92.1M | **3.156%** *(2.920% ho1k)* | **3.024%** *(2.996% macro)* | **8.70% / 8.30%** | — |

*(Note: Document-level exact match is strict across ~2,000-character multi-paragraph documents; at the line level across `24,538` aligned dev lines, exact match is **`31.28%`** on `17.8M` Char.)*

### 4.2 Ensembling Ablation (Why Peer-Strength & Learned Reranking Matter)
- **Naive voting failed:** Unweighted MBR voting with weaker models (`3.63%`, `3.89%`, `4.17%`) degraded `17.8M` Char (`3.18% → 3.39–3.43%`) because weaker models outvoted the champion.
- **Learned GBDT progression (exact same 3,000 dev docs, 95% paired bootstrap CI vs. `42.8M` L2R alone):**
  - `42.8M` L2R + `17.8M` R2L (2-judge): `-0.0191 pts` OOF / `-0.0274 pts` on 1,000-doc untouched holdout.
  - Adding `6.4M` BiLSTM-CTC (3-judge): doubled gain to `-0.0396 pts` OOF / `-0.0424 pts` holdout.
  - Upgrading R2L to symmetric `42.8M` (`49.4%` vs `50.6%` win split on disagreements; `-0.301 pts` 2-way oracle headroom): **`-0.1003 pts`** OOF (`3.2564% → 3.1561%` raw, 95% CI `[-0.1174, -0.0832]`) and **`-0.0779 pts`** on the strict 1,000-doc untouched holdout (`2.9977% → 2.9198%` raw, `2.7995%` stripped, 95% CI `[-0.1095, -0.0478]`).
- **Beam-combo ablation (`42.8M` + `42.8M` + `6.4M` CTC):** `(5,1)` `2.9355%` → `(5,2)` `2.9253%` → `(5,4)` `2.9233%` → **`(4,4)` `2.9198%`** (best holdout + faster inference).

### 4.3 Error Analysis & Dataset Noise Floor
Stratified analysis across all `24,538` aligned dev lines (`17.8M` Char):
- **Error distribution:** `31.28%` of lines have `0%` CER (character-exact), `83.49%` are `<= 5%` CER, while just **`5.73%`** of lines (`10%+` CER) cause **`33.18%`** of all character edits.
- **Dataset noise floor:** **0 of the Top 20** word substitutions are genuine transliteration errors:
  - `12 / 20` are inconsistent hamza/yaa spelling in the reference (`ان/إن`, `فى/في`, `او/أو`, `ايه/إيه`, `انا/أنا`).
  - `8 / 20` are MSA-vs-Egyptian paraphrases in the reference (`علشان/عشان`, `لكن/بس`, `التي/اللي`, `قوي/أوي`, `لأن/عشان`).
- **Orthographic sensitivity:** Folding Eastern/Western digits + `أ/إ/آ/ا`, `ى/ي`, `ة/ه` drops `3.18% → 2.89%` CER (`8.69% → 7.63%` WER), confirming that ~`2.5–2.9%` CER is close to the irreducible dataset noise floor.

---

## 5. Final Model Selection & Justification

We select **[`og_ensemble_bidir_l2r42.8M_r2l42.8M_ctc6.4M_gbdt`](https://nlp.gp.ahmedsobhy.net/#/experiments/2/runs/10f9890339b44ef28f669612c4bb0ff0)** (`42.8M` L2R `beam=4` + `42.8M` R2L `beam=4` + `6.4M` BiLSTM-CTC greedy + 43-feature GBDT reranker) as our final submission model because:

1. **Lowest Verified CER Across Every Split:** Achieves **`3.156%` raw CER** (`2.996%` macro CER, `3.024%` stripped CER, `8.70%` raw WER) across all `3,000` dev docs (5-fold document-grouped OOF) and **`2.920%` raw CER** (`2.800%` stripped) on the `1,000`-doc untouched holdout — a statistically significant **`-0.100 pts`** improvement over our strongest single `42.8M` Transformer (`95% CI [-0.117, -0.083]`).
2. **Complementary Inductive Biases:** Opposite-direction `42.8M` L2R + `42.8M` R2L cancel autoregressive drift at opposite ends of sentences, while `6.4M` BiLSTM-CTC provides a fast monotonic guard against repetition loops and MSA drift.
3. **Production & Test-Format Robustness:** Preserves tashkeel (`--keep-tashkeel`), avoids truncation on long paragraphs via lossless `chunk=400` splitting, and runs comfortably on a single consumer GPU (`< 2.5 GB` VRAM in FP16) via `scripts/decode_ensemble.py`.

---

## 6. Team Workload Division *(Template Placeholder)*

| Team Member | Responsibilities |
| :--- | :--- |
| Omar Gamal | EDA & Bayes-optimal digit analysis, `v2_pure` leak-free pipeline & lossless chunking, BPE/Unigram/Char tokenization study, `Transformer V1 → V2` (8M/18M/42.8M L2R & R2L) + `BiLSTM-CTC` + 3-judge GBDT reranker, error analysis, MLflow tracking & Gradio demo. |
| *[Teammate 2]* | *[Fill in]* |
| *[Teammate 3]* | *[Fill in]* |
| *[Teammate 4]* | *[Fill in]* |

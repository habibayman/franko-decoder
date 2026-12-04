# Tokenization Research: Egyptian Arabizi (Franco) → Arabic Script Neural Transliteration

> **Task Context:** Egyptian Arabizi (Latin + Arabizi numerals `2, 3, 5, 7, ...`) → unnormalized Egyptian Arabic script (preserving full hamzas `أ إ آ ء ؤ ئ`, taa marbuta `ة`, and verbatim copying of Latin acronyms/math present in ~33% of documents).
> **Data & Constraints:** ~4.38M aligned paragraph/line pairs (median 172 chars, p95 546 chars); trained **from scratch** (no pretrained models); evaluated primarily on **CER** (plus WER & exact match); must compare ≥3 feature representations (including character vs. word suitability); local GPU is GTX 1650 (4 GB VRAM) with optional cloud GPU training.

---

## 1. Executive Recommendation

For a competitive, from-scratch neural transliteration system evaluated on **CER** over 4.38M long-ish (median 172, p95 546 chars) pairs with ~33% code-mixed Latin/math content, **no single tokenization dominates on both accuracy and compute**. The optimal strategy is a **two-track design** that also cleanly satisfies the 3+ representation requirement and yields a strong CER ensemble:

1. **Primary Workhorse (Best CER-per-FLOP & GTX 1650 / Cloud Sweet Spot):** **Shared Small-Vocabulary SentencePiece Unigram LM (`4k`–`8k`, ablating `2k` and `16k`) with Subword Regularization** (`alpha = 0.1–0.2`, `nbest_size = -1`) — or **Shared Small-Vocab BPE (`4k`–`8k`) with BPE-Dropout (`p = 0.1`)**.
   - Compresses p95 length from ~546 chars to ~140–170 tokens (~3.5× shorter), cutting Transformer self-attention cost by ~10–12× and making full-dataset training feasible on limited VRAM.
   - Probabilistic subword sampling during training exposes the model to near-character decompositions of the same Franco words, imparting character-level spelling-noise robustness while keeping deterministic, fast decoding at inference time ([Kudo, 2018](https://aclanthology.org/P18-1007/); [Provilkov et al., 2020](https://aclanthology.org/2020.acl-main.170/)).
   - A **shared** source–target vocabulary with `byte_fallback=True` and `normalization_rule_name="identity"` enables tied embeddings and lossless verbatim copying of the ~33% Latin acronyms/math without corrupting Arabic hamzas or taa marbuta.
2. **CER Gold-Standard Anchor & Ensemble Partner (Cloud GPU / Short-Window):** **Pure Character-Level (or Asymmetric Char-Encoder → Small-Subword/Char Decoder) Transformer**.
   - Directly optimizes character-level likelihood (aligned with **CER**), eliminates OOV entirely, maximizes robustness to noisy Franco orthography, and does not degrade with larger beam sizes ([Shazal et al., 2020](https://aclanthology.org/2020.wanlp-1.15/); [Libovický et al., 2022](https://aclanthology.org/2022.findings-acl.193/); [Xue et al., 2022](https://aclanthology.org/2022.tacl-1.17/)).
   - Too slow as the sole iteration vehicle on a 4 GB GTX 1650 at 546-char sequences, so use it as a cloud-trained anchor (or chunked-window model) and ensemble/rerank it with the regularized `4k`/`8k` Unigram & BPE-Dropout models.
3. **Word-Level Baseline (Controlled Comparison Only):** **Unsuitable for production CER** due to extreme OOV rates on unstandardized Franco spellings, Arabic clitic morphology, and arbitrary Latin/math tokens. Include a controlled word-level (or char-to-word hybrid) baseline strictly to empirically demonstrate why word-level fails relative to character and subword representations.

---

## 2. Tokenization Strategy Comparison

Sequence lengths below are estimated for our corpus distribution (**median 172 chars, p95 546 chars**).

| Dimension | Pure Character (`~160–250` vocab) | Small-Vocab Unigram / BPE (`2k–8k`) + Regularization | Large-Vocab BPE (`16k–32k+`) | Word-Level / Char-to-Word Hybrid (`32k–100k+`) |
| :--- | :--- | :--- | :--- | :--- |
| **Expected CER** | **Best / Tied-Best** on noisy Franco, rare words, hamza/taa-marbuta precision; single-step error = 1 char. | **Best / Tied-Best** overall; regularization recovers char-level noise robustness while leveraging multi-char context. | **Worse CER**; single wrong subword causes 3–8 char edit-distance errors; tail tokens under-trained (Zipfian imbalance). | **Worst CER**; `<unk>` emissions and rigid lexical memorization cause catastrophic multi-char errors. |
| **Sequence Length (med / p95)** | ~172 / ~546 tokens (1.0×) | ~45–60 / ~140–185 tokens (~3–4× compression) | ~35–45 / ~110–140 tokens (~4–5× compression) | ~28–35 / ~90–110 tokens (~5–6× compression) |
| **OOV & Spelling-Noise Robustness** | **Zero OOV**; natively handles vowel omissions, elongations (`sallllem`), and dialectal variants (`7abibi`/`7abeby`). | **Zero OOV** (with `byte_fallback=True`); Unigram sampling / BPE-dropout trains compositional backoff to characters. | **Fragile**; deterministic greedy merges fracture misspelled Franco into unfamiliar subword fragments. | **Severe OOV** on Franco; char-encoder + word-decoder mitigates source OOV but still fails on unseen target inflections. |
| **Verbatim Copying (Latin / Math / Numbers)** | **Trivial & exact**; every Latin letter, digit, and math symbol is a shared primitive token. | **Strong** if using a **shared** vocab + `byte_fallback=True` + `identity` normalization. | **Moderate–Poor**; rare acronyms split inconsistently between src and tgt if vocab is not shared. | **Poor**; unseen acronyms, variable names, and equations map to `<unk>`. |
| **Training & Decoding Speed** | **Slow (3–5× slower)**; quadratic $O(L^2)$ attention at $L=546$ strains 4 GB VRAM and slows autoregressive decoding. | **Fast**; fits comfortably on GTX 1650 (with fp16 + grad accum) and scales rapidly on cloud GPUs. | **Fastest** sequence length, but large output softmax (`32k+`) increases VRAM and slows final projection. | **Fastest** sequence length, but massive embedding/softmax matrices (`50k–100k+`) dominate VRAM on 4 GB GPU. |
| **Beam Search Behavior** | Stable even at large beam sizes ([Libovický et al., 2022](https://aclanthology.org/2022.findings-acl.193/)). | Stable at standard beams (`4–8`) with length penalty. | Can suffer length bias / degeneration at large beams. | High risk of `<unk>`-avoidance hallucinations. |

---

## 3. Primary-Source Evidence

### 3.1 Arabizi & Neural Transliteration Literature

* **Al-Badrashiny, Eskander, Habash, & Rambow (CoNLL 2014)** — *Automatic Transliteration of Romanized Dialectal Arabic* ([ACL Anthology `W14-1604`](https://aclanthology.org/W14-1604/)).
  * Demonstrated on Egyptian Arabizi → CODA Arabic that transliteration is fundamentally a **character-level transduction** problem (via character FSTs) constrained by morphological and contextual disambiguation, because Arabizi maps phonology inconsistently across writers (e.g., `3`→ع, `7`→ح, `2`→ء/أ/إ).
* **Rosca & Breuel (arXiv 2016)** — *Sequence-to-Sequence Neural Network Models for Transliteration* ([arXiv:1610.09565](https://arxiv.org/abs/1610.09565)).
  * Established end-to-end **character-level** seq2seq neural models on Arabic↔English transliteration, showing that character-level neural transducers eliminate hand-crafted alignment pipelines while directly modeling cross-script grapheme/phoneme correspondences.
* **Guellil, Azouaou, Abbas, & Sadat (Social MT / EAMT 2017)** — *Arabizi Transliteration of Algerian Arabic Dialect into Modern Standard Arabic* (First Workshop on Social Media and User Generated Content Machine Translation, EAMT 2017).
  * Showed that **character-based neural machine transliteration (NMTR)** outperforms statistical baselines on noisy social-media Arabizi, specifically because character modeling handles non-standard spellings and letter repetitions where word-level models collapse.
* **Merhav & Ash (COLING 2018)** — *Design Challenges in Named Entity Transliteration* ([ACL Anthology `C18-1053`](https://aclanthology.org/C18-1053/)).
  * Benchmarked WFSTs, RNN encoder-decoders, and **Transformers** on English → Arabic/Russian/Hebrew/Japanese transliteration. Transformers matched or outperformed RNNs and WFSTs at fine-grained character/subword script mapping, particularly on long-tail variants.
* **Chen, Banchs, Zhang, Duan, & Li (NEWS 2018)** — *Report of NEWS 2018 Named Entity Transliteration Shared Task* ([ACL Anthology `W18-2409`](https://aclanthology.org/W18-2409/)) & **Kundu, Paul, & Pal (NEWS 2018)** — *A Deep Learning Based Approach to Transliteration* ([ACL Anthology `W18-2411`](https://aclanthology.org/W18-2411/)).
  * Across the NEWS transliteration benchmarks (evaluated on character-level edit similarity / accuracy), **character-level** neural seq2seq and Transformer architectures consistently formed the top-performing paradigm because transliteration requires monotonic local grapheme alignment rather than coarse semantic word units.
* **Shazal, Usman, & Habash (WANLP 2020)** — *A Unified Model for Arabizi Detection and Transliteration using Sequence-to-Sequence Models* ([ACL Anthology `2020.wanlp-1.15`](https://aclanthology.org/2020.wanlp-1.15/)).
  * Directly relevant to our **~33% code-mixed Latin/math** requirement: unified detection (deciding what to copy verbatim vs. transliterate) and transliteration into a single seq2seq model (80.6% word accuracy, 58.7 BLEU). Used **character-level** seq2seq generation augmented with FastText subword/word contextual features—confirming that fine-grained character generation handles Arabizi spelling variance while wider context resolves code-switching and Arabic orthographic ambiguity (e.g., hamzas and taa marbuta).

### 3.2 Subword Regularization, Vocabulary Sizing, and Character vs. Subword Trade-offs

* **Kudo (ACL 2018)** — *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates* ([ACL Anthology `P18-1007`](https://aclanthology.org/P18-1007/)) & **Kudo & Richardson (EMNLP 2018)** — *SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing* ([ACL Anthology `D18-2012`](https://aclanthology.org/D18-2012/)).
  * Introduced the **Unigram LM** tokenizer and **subword regularization** (sampling candidate segmentations via `nbest_size` and temperature `alpha`), treating raw text (including whitespace) as an end-to-end reversible character stream. Sampling diverse segmentations improves robustness to out-of-domain and noisy inputs without slowing down inference.
* **Provilkov, Emelianenko, & Voita (ACL 2020)** — *BPE-Dropout: Simple and Effective Subword Regularization* ([ACL Anthology `2020.acl-main.170`](https://aclanthology.org/2020.acl-main.170/)).
  * Stochastically drops BPE merges with probability `p` (typically `p = 0.1`) during training while keeping deterministic BPE (`p = 0`) at inference. Improved quality by up to **2.3–3.0 BLEU** over standard BPE (and up to **+0.9 BLEU** over Unigram regularization in several settings) and significantly increased **robustness to spelling errors and character-level noise** by forcing the model to learn compositional subword/character backoff.
* **Bostrom & Durrett (Findings of EMNLP 2020)** — *Byte Pair Encoding is Suboptimal for Language Model Pretraining* ([ACL Anthology `2020.findings-emnlp.414`](https://aclanthology.org/2020.findings-emnlp.414/)).
  * Showed that **Unigram LM** produces tokens that align better with linguistic morphology and avoids the greedy bottom-up fragmentation artifacts of standard BPE, matching or outperforming BPE on downstream tasks—a particular advantage for morphologically rich Egyptian Arabic (prefixes `بـ / هـ / مـ / الـ`, suffixes `ـش / ـها / ـهم / ة`).
* **Gowda & May (Findings of EMNLP 2020)** — *Finding the Optimal Vocabulary Size for Neural Machine Translation* ([ACL Anthology `2020.findings-emnlp.352`](https://aclanthology.org/2020.findings-emnlp.352/)).
  * Analyzed the Zipfian trade-off between shorter sequence length and rare-token class imbalance. Smaller vocabularies (e.g., `8k` or smaller, rather than default `32k`) consistently beat large vocabularies when tail tokens are sparse. Practical heuristic: choose the largest vocab where **≥95% of token types appear ≥100 times** in training.
* **Cherry, Foster, Bapna, Firat, & Macherey (EMNLP 2018)** — *Revisiting Character-Based Neural Machine Translation with Capacity and Compression* ([ACL Anthology `D18-1461`](https://aclanthology.org/D18-1461/)), **Libovický, Schmid, & Fraser (Findings of ACL 2022)** — *Why Don't People Use Character-Level Machine Translation?* ([ACL Anthology `2022.findings-acl.193`](https://aclanthology.org/2022.findings-acl.193/)), and **Xue et al. (TACL 2022)** — *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models* ([ACL Anthology `2022.tacl-1.17`](https://aclanthology.org/2022.tacl-1.17/)).
  * Together these establish the exact trade-off we face: pure character/byte models excel at **source-side spelling noise, pronunciation/transliteration tasks, and beam-size stability** (ByT5 also shows allocating a deeper encoder than decoder—e.g., 3:1 encoder-to-decoder ratio—helps byte/char models), **but** suffer **~3–5× slower training/decoding** and high $O(L^2)$ memory cost on long sequences (`p95 = 546` chars).

---

## 4. Concrete Design Recommendations

### 4.1 Vocabulary Sizes to Test

Given 4.38M aligned pairs (~750M characters per side), our data is large enough to support up to `8k–16k` without severe tail sparsity, **but** because our metric is **CER** and the task is cross-script transliteration (not semantic translation), smaller vocabularies keep error granularity tight and encourage phonetic generalization:

| Tier | Vocab Size | Purpose |
| :--- | :--- | :--- |
| **Char** | `~180–250` (exact corpus charset + special tokens) | Gold-standard CER anchor & zero-OOV baseline (cloud GPU or chunked training). |
| **Small Subword (Primary)** | **`4,000`** and **`8,000`** | Primary sweet spot for CER + speed + 4 GB VRAM feasibility. Run Gowda & May's check (verify ≥95% of tokens have ≥100 occurrences). |
| **Micro Subword (Ablation)** | **`2,000`** | Tests whether near-phoneme/digraph granularity (`sh`, `kh`, `ch`, `gh`, `el`, `ال`, `ين`) beats `4k`/`8k` on CER. |
| **Medium Subword (Ablation)** | **`16,000`** | Upper-bound check; expect diminishing or negative CER returns vs. `4k–8k` due to larger per-error edit distance. |
| **Word-Level (Baseline)** | **`32,000–50,000`** (with `<unk>`) | Required comparison baseline to document word-level unsuitability on Franco OOV and CER. |

### 4.2 Shared vs. Separate Source/Target Vocabulary

**Use a SHARED source + target vocabulary** (trained jointly on concatenated Franco + Arabic training text, with **tied encoder/decoder/output projection embeddings**):

1. **Verbatim Copying (~33% of docs):** Latin acronyms (`API`, `NLP`, `CPU`), English code-switched words, punctuation, and math expressions (`x^2 + 3y = 10`) exist in **both** source and target. A shared vocabulary assigns them identical token IDs and shared embeddings, making identity-copying trivial for cross-attention.
2. **Parameter & VRAM Efficiency:** Tying encoder, decoder, and output softmax embeddings cuts embedding parameters by 3× (critical on a 4 GB GTX 1650).
3. **Arabizi Digit Disambiguation:** Digits (`2, 3, 5, 7, 8, 9`) appear in Franco words (`7abibi`, `3ashan`) AND as literal math/numbers (`2024`, `3.14`). With `split_digits=True` (see below), the model sees digits uniformly in both scripts and uses surrounding context to decide whether to transliterate (`7` → `ح`) or copy (`7` → `7`).
4. *Caveat:* Only consider **separate** vocabularies if you test a hybrid **Char-Encoder (`~150` Latin/ASCII/digits) → Subword-Decoder (`4k` Arabic + ASCII)** architecture, where the encoder has zero need for Arabic subwords.

### 4.3 Critical SentencePiece & Regularization Settings

When training SentencePiece on **unnormalized Egyptian Arabic + Franco + math**, default flags will silently degrade CER. Use these exact settings:

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="train_joint_franco_arabic.txt",
    model_prefix="sp_unigram_4k",
    model_type="unigram",               # or "bpe" for BPE-dropout track
    vocab_size=4000,                    # test 2000, 4000, 8000
    character_coverage=1.0,             # keep all valid Arabic/Latin/math chars
    normalization_rule_name="identity", # CRITICAL: never NFKC-normalize hamzas/digits/math!
    byte_fallback=True,                 # CRITICAL: zero <unk> on rare Unicode/symbols
    split_digits=True,                  # isolates Arabizi digits (2,3,5,7,8,9) & math numbers
    allow_whitespace_only_pieces=True,  # preserves exact spacing/formatting for CER
    remove_extra_whitespaces=False,     # preserves whitespace fidelity if test metric checks it
    input_sentence_size=2_000_000,      # subsample for fast SP training on 4.38M pairs
    shuffle_input_sentence=True,
)
```

* **Why `normalization_rule_name="identity"` is mandatory:** SentencePiece's default `nmt_nfkc` normalizer rewrites compatibility characters, superscripts/math symbols, and certain Arabic presentation forms, which can introduce systematic CER penalties against an unnormalized reference.
* **Subword Regularization (on-the-fly in DataLoader during training ONLY; deterministic at val/test):**
  * **Unigram LM:** `sp.encode(text, out_type=int, enable_sampling=True, nbest_size=-1, alpha=0.15)` (tune `alpha ∈ {0.1, 0.2}`; `alpha=0.1` is gentler, `0.2` is stronger).
  * **BPE-Dropout:** `sp.encode(text, out_type=int, enable_sampling=True, alpha=0.1)` (in SentencePiece BPE mode, `alpha` is the merge dropout probability $p$; [Provilkov et al., 2020](https://aclanthology.org/2020.acl-main.170/) recommend `p = 0.1`).
  * **Source-side vs. Both-sides:** Apply regularization **at minimum on the Franco source** (where spelling noise lives); test applying it on the Arabic target as well (often helps hamza/morphological generalization, though slightly slower convergence).

### 4.4 Hardware-Aware Execution (GTX 1650 4 GB vs. Cloud GPU)

* **Local GTX 1650 (4 GB VRAM):** Use `4k` or `8k` shared Unigram/BPE with `bf16`/`fp16` mixed precision, gradient checkpointing, dynamic length-bucketed batching (e.g., `max_tokens = 2048–4096`), and gradient accumulation to reach an effective batch size of ~32k–64k tokens. Pure character-level at `p95 = 546` will bottleneck heavily on 4 GB VRAM unless restricted to short-window chunks (`≤256` chars).
* **Cloud GPU (e.g., T4/L4/A100):** Train the full-sequence **Character-level** Transformer (consider ByT5's asymmetric 3:1 encoder:decoder depth ratio, e.g., 6-layer encoder / 2-layer or 3-layer decoder, which cuts autoregressive decoding time by ~2× while preserving source-side disambiguation capacity; [Xue et al., 2022](https://aclanthology.org/2022.tacl-1.17/)).

---

## 5. Covering the 3+ Representations Requirement & Ensembling Strategy

This design naturally satisfies the requirement to evaluate **at least 3 distinct feature representations** (including character vs. word suitability) while turning the experiments directly into a competitive ensemble:

1. **Representation 1 — Pure Character-Level** (vocab ~200): Demonstrates zero-OOV phonetic fidelity, hamza precision, and noise robustness (with documented speed/VRAM trade-off).
2. **Representation 2 — Subword Unigram LM (`4k` / `8k`) + Subword Regularization**: Primary high-efficiency representation; morphologically better aligned for Arabic than greedy BPE.
3. **Representation 3 — Subword BPE (`4k` / `8k`) + BPE-Dropout (`p = 0.1`)**: Alternative subword segmentation inductive bias; strong spelling-noise resilience.
4. **Representation 4 — Word-Level (or Char-Encoder → Word-Decoder) Baseline**: Controlled ablation proving why word-level fails on Franco OOV, Latin/math copying, and CER.

### Competitive Ensembling Across Different Vocabularies
Because a **Character-level** model, a **`4k` Unigram** model, and an **`8k` BPE-Dropout** model have **different tokenizations**, you cannot average their per-step token logits directly. Instead, use **Minimum Bayes Risk (MBR) decoding on CER** (or character-level N-best reranking):
1. Generate top-$k$ hypotheses (e.g., $k = 5$–$8$ via beam search) from each diverse model (Char + Unigram-4k + BPE-Dropout-8k).
2. Pool all unique detokenized candidate strings $H$.
3. Select the candidate $\hat{y} = \arg\min_{y \in H} \sum_{y' \in H} P(y') \cdot \text{CER}(y, y')$ (weighted by model confidence/validation quality).

This directly optimizes the competition's exact **CER** metric and exploits the complementary error profiles of character-level and subword-level models.

---

## 6. References

1. Al-Badrashiny, M., Eskander, R., Habash, N., & Rambow, O. (2014). *Automatic Transliteration of Romanized Dialectal Arabic*. CoNLL 2014. https://aclanthology.org/W14-1604/
2. Rosca, M., & Breuel, T. (2016). *Sequence-to-Sequence Neural Network Models for Transliteration*. arXiv:1610.09565. https://arxiv.org/abs/1610.09565
3. Guellil, I., Azouaou, F., Abbas, M., & Sadat, F. (2017). *Arabizi Transliteration of Algerian Arabic Dialect into Modern Standard Arabic*. First Workshop on Social Media and User Generated Content Machine Translation (Social MT / EAMT 2017).
4. Merhav, Y., & Ash, S. (2018). *Design Challenges in Named Entity Transliteration*. COLING 2018. https://aclanthology.org/C18-1053/
5. Chen, N., Banchs, R. E., Zhang, M., Duan, X., & Li, H. (2018). *Report of NEWS 2018 Named Entity Transliteration Shared Task*. NEWS 2018 (ACL). https://aclanthology.org/W18-2409/
6. Kundu, S., Paul, S., & Pal, S. (2018). *A Deep Learning Based Approach to Transliteration*. NEWS 2018 (ACL). https://aclanthology.org/W18-2411/
7. Kudo, T. (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates*. ACL 2018. https://aclanthology.org/P18-1007/
8. Kudo, T., & Richardson, J. (2018). *SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing*. EMNLP 2018. https://aclanthology.org/D18-2012/
9. Cherry, C., Foster, G., Bapna, A., Firat, O., & Macherey, W. (2018). *Revisiting Character-Based Neural Machine Translation with Capacity and Compression*. EMNLP 2018. https://aclanthology.org/D18-1461/
10. Shazal, A., Usman, A., & Habash, N. (2020). *A Unified Model for Arabizi Detection and Transliteration using Sequence-to-Sequence Models*. WANLP 2020. https://aclanthology.org/2020.wanlp-1.15/
11. Provilkov, I., Emelianenko, D., & Voita, E. (2020). *BPE-Dropout: Simple and Effective Subword Regularization*. ACL 2020. https://aclanthology.org/2020.acl-main.170/
12. Bostrom, K., & Durrett, G. (2020). *Byte Pair Encoding is Suboptimal for Language Model Pretraining*. Findings of EMNLP 2020. https://aclanthology.org/2020.findings-emnlp.414/
13. Gowda, T., & May, J. (2020). *Finding the Optimal Vocabulary Size for Neural Machine Translation*. Findings of EMNLP 2020. https://aclanthology.org/2020.findings-emnlp.352/
14. Libovický, J., Schmid, H., & Fraser, A. (2022). *Why Don't People Use Character-Level Machine Translation?* Findings of ACL 2022. https://aclanthology.org/2022.findings-acl.193/
15. Xue, L., Barua, A., Constant, N., Al-Rfou, R., Narang, S., Kale, M., Roberts, A., & Raffel, C. (2022). *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*. TACL 2022. https://aclanthology.org/2022.tacl-1.17/

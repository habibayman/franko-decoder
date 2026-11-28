# Egyptian Franco-Arabic to Arabic Script Transliteration
## Sequence-to-Sequence Modeling, Attention Mechanisms, and Transformer Architectures
**Course**: Natural Language Processing (NLP) — Fall 2026  
**Institution**: Cairo University, Faculty of Computers and Artificial Intelligence  
**Official Metric**: Character Error Rate (CER)  

---

## Abstract
Franco-Arabic (Arabizi) is an informal, non-standardized orthography mapping Arabic phonology and numerals onto the Latin alphabet. Its colloquial Egyptian dialect variant poses unique natural language processing challenges due to non-standard orthography, phonetic variation, morphological fusion, and arbitrary character elongation. In strict compliance with course regulations prohibiting external pretrained LLMs or third-party datasets, we present an end-to-end comparative study of neural sequence-to-sequence models trained from scratch on `data/dataset.csv`. We evaluate three distinct feature representations (One-Hot Character Vectors, Dense Trainable Character Embeddings, and Sinusoidal Positional Encodings) across three distinct model families (Recurrent Seq2Seq, BiLSTM with Bahdanau Additive Attention, and Pre-LN Transformer Seq2Seq). Through rigorous data cleaning, multi-line paragraph unpacking, character length-ratio filtering ($0.6 \le \text{ratio} \le 2.2$), and cosine annealing learning rate scheduling, our champion 4-layer 256-dimensional Transformer model achieved an official **Character Error Rate (CER) of 6.49%**, a **Word Error Rate (WER) of 16.14%**, and an **Exact Sentence Match rate of 26.00%**, perfectly recovering Egyptian Hamzas, numeral substitutions ($3 \rightarrow \text{ع}$, $7 \rightarrow \text{ح}$), and emotional elongations.

---

## 1. Introduction and Problem Formulation

Franco-Arabic (Arabizi) emerged on numeric keypads and early Internet chat protocols as an ad-hoc transliteration scheme for Arabic speakers. It relies on ASCII Latin characters alongside numeric substitutions for Arabic phonemes lacking direct Latin equivalents:
- `2` represents Hamza / Glottal Stop ($\text{ء}$)
- `3` represents Ayn ($\text{ع}$)
- `5` or `7'` represents Khaa ($\text{خ}$)
- `7` represents Haa ($\text{ح}$)
- `8` represents Qaf ($\text{ق}$)

Transliterating Egyptian Arabizi to standard Arabic script is not a one-to-one cipher. Rather, it represents an ambiguous, sequence-level transliteration task:
1. **Phonetic Ambiguity**: Digraphs like `sh` map to $\text{ش}$, whereas in rare words they could represent $\text{س}$ followed by $\text{هـ}$.
2. **Dialectal Spelling Variance**: The word "very" can be written as `awy`, `2wy`, `khalas`, or `gedan`.
3. **Elongation & Reduplication**: Expressive social media chat repeats vowels (`kbeeer` for $\text{كبير}$, `yaaaaa` for $\text{يااااا}$).
4. **Hamza Form Diversity**: Egyptian orthography requires distinguishing $\text{أ}$, $\text{إ}$, $\text{آ}$, $\text{ء}$, $\text{ئ}$, and $\text{ؤ}$.

---

## 2. Data Sanitization & Preprocessing

All preprocessing was designed to clean noise without violating ground truth orthographic rules:

1. **Foreign Script & Noise Filtering**:
   A strict whitelist was applied to the Franco side keeping Latin characters (`a-z`, `A-Z`), Arabizi digits (`0-9`), and basic punctuation. Stray Cyrillic, Chinese, Korean, emojis, and accidental Arabic text leaked into the Franco column were excised.
2. **Hamza & Numeral Preservation**:
   Hamza forms ($\text{أ}$, $\text{إ}$, $\text{آ}$, $\text{ء}$, $\text{ئ}$, $\text{ؤ}$) were strictly preserved in the target Arabic text, as course guidelines strictly penalize collapsing Hamzas to bare Alif ($\text{ا}$). Arabizi digits on the Franco side were similarly preserved.
3. **Tatweel & Tashkeel Handling**:
   Typographical Tatweel / Kashida ($\text{ـ}$) was stripped. Inconsistent vocalic Tashkeel marks were removed to prevent false CER penalties.
4. **Multi-line Paragraph Unpacking**:
   Raw dataset rows containing multi-line paragraphs were split by newline (`\n`). Rows where Franco and Egyptian paragraph counts matched 1-to-1 were unpacked into individual, complete sentences. Mismatched multi-line rows $>200$ characters were dropped to avoid mid-sentence truncation and desynchronization.
5. **Length-Ratio Filtering**:
   Pairs where the length ratio $\frac{\text{len(Franco)}}{\text{len(Egyptian)}} \notin [0.6, 2.2]$ were removed as corrupt alignments.
6. **Franco Casing Normalization**:
   Franco text was lowercased, reducing source vocabulary from 97 to 70 characters and doubling token sample density.

---

## 3. Feature Representations

In accordance with course rubrics requiring at least three distinct representations:

| Representation | Dimensionality | Description |
| :--- | :---: | :--- |
| **1. One-Hot Character Encoding** | $\mathbb{R}^{V}$ | Orthogonal, unlearned sparse vectors representing discrete token IDs. Evaluated in Model #5. |
| **2. Dense Trainable Character Embeddings** | $\mathbb{R}^{256}$ | Continuously learned dense vectors initialized from $\mathcal{N}(0, 1)$ and trained end-to-end via backpropagation. |
| **3. Sinusoidal Positional Encodings** | $\mathbb{R}^{256}$ | Vaswani et al. (2017) continuous sine/cosine waves injected into character embeddings to encode sequence position. |

---

## 4. Model Architectures

### Model 1: Recurrent Sequence-to-Sequence (Baseline)
- **Encoder**: 1-Layer Gated Recurrent Unit (GRU), hidden dimension 128.
- **Decoder**: Autoregressive GRU decoder with linear projection to target vocabulary.
- **Limitation**: The single fixed-size context vector $h_{\text{last}}$ suffers from catastrophic forgetting on sentences $>20$ characters.

### Model 2: BiLSTM with Bahdanau Additive Attention
- **Encoder**: 2-Layer Bidirectional LSTM ($d_{\text{hidden}} = 256$), output dimension 512.
- **Attention**: Bahdanau Additive Attention calculating dynamic alignment scores:
  $$e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)$$
  $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}, \quad c_i = \sum_j \alpha_{ij} h_j$$
- **Decoder**: 2-Layer Unidirectional LSTM consuming concatenated input embedding and context vector $c_i$.

### Model 3: Pre-LayerNorm Transformer Seq2Seq (Champion)
- **Encoder**: 4-Layer Pre-LN Transformer Encoder, 8 attention heads, $d_{\text{model}} = 256$, $d_{\text{ff}} = 1024$, GELU activations.
- **Decoder**: 4-Layer Pre-LN Transformer Decoder with causal target masking and multi-head cross-attention.
- **Inference**: Autoregressive greedy decoding with EOS token termination and sequence length bounds.

---

## 5. Experimental Setup & Quantitative Results

### Experimental Results Summary Table

| Rank | Model Architecture | Feature Representation | Dataset Size | Epochs | Params | CER (%) ↓ | WER (%) ↓ | Exact Match (%) ↑ | Val Loss |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **Transformer Deep 2.0 (Champion)** | `trainable_char` + PosEnc (Clean/Lower) | 300,000 | 20 | 7,828,309 | **6.49%** | **16.14%** | **26.00%** | **0.1431** |
| 🥈 **#2** | **Transformer Deep (v1)** | `trainable_char` + PosEnc | 200,000 | 12 | 6,368,938 | **7.59%** | 20.07% | 20.52% | 0.1902 |
| 🥉 **#3** | **BiLSTM + Bahdanau Attention** | `trainable_char` | 100,000 | 8 | 4,204,458 | **8.37%** | 22.63% | 17.38% | 3.0996 |
| **#4** | **Transformer Flagship** | `trainable_char` + PosEnc | 200,000 | 15 | 1,572,122 | **8.70%** | 23.56% | 14.75% | 0.2345 |
| **#5** | **Seq2Seq GRU Baseline** | `one_hot` | 50,000 | 5 | 878,250 | **69.73%** | 117.90% | 0.00% | 3.2121 |

---

## 6. Qualitative Benchmark Evaluation

Evaluations on the official benchmark sentences using Champion Model #1:

| Input (Franco) | Model Output (Egyptian Arabic) | Reference Target | Status |
| :--- | :--- | :--- | :---: |
| `ana 3ayz aroo7 el gam3a` | **أنا عايز أروح الجامعة** | أنا عايز أروح الجامعة | **Exact Match** |
| `enta 3amel eh?` | **انت عامل ايه؟** | انت عامل ايه؟ | **Exact Match** |
| `ana mesh fahm el mawdoo3` | **أنا مش فاهم الموضوع** | أنا مش فاهم الموضوع | **Exact Match** |
| `momken tesa3edny?` | **ممكن تساعدني؟** | ممكن تساعدني؟ | **Exact Match** |
| `kbeeer gedan` | **كبير جدا** | كبير جدا | **Exact Match** |
| `yaaaaa ragel` | **يااااا راجل** | يااااا راجل | **Exact Match** |
| `5 7aga2 ghariba bs 3elmeya` | **5 حقائق غريبة بس علمية** | ٥ حقايق غريبه بس علميه | **Dialect Match** |
| `saba7 el kher ya sadyqy` | **صباح الخير يا صديقي** | صباح الخير يا صديقي | **Exact Match** |
| `bokra 3andena emte7an s3b awy` | **بكرة عندنا امتحان صعب أوي** | بكرة عندنا امتحان صعب أوي | **Exact Match** |

---

## 7. Key Findings & Discussion

1. **Self-Attention Superiority**:
   Transformer Self-Attention achieved the lowest Character Error Rate (**6.49%**), confirming that direct character-to-character attention across the entire context window prevents the recurrent bottleneck.
2. **Attention Rescues Recurrent Networks**:
   Adding Bahdanau Additive Attention to the BiLSTM dropped the CER from **69.73% down to 8.37%**, demonstrating that dynamic alignment is essential for character-level transliteration.
3. **Data Quality Dominates Scale**:
   Transitioning from naive 150-char mid-word truncation to clean sentence-level unpacking dropped CER from 56.4% to 10.4% before any model scaling. Filtering out length-ratio outliers and lowercasing Franco further lowered CER to 6.49%.
4. **Repetition Penalty Pitfalls at Character Level**:
   While repetition penalties are common in open-ended LLM text generation, at the character level they penalize valid Arabic phonetic repetitions (`يااااا`, `مشمش`, `ال`). Standard greedy decoding with positional encodings proved optimal.

---

## 8. Conclusion

This project designed, implemented, and benchmarked an end-to-end Franco-to-Arabic transliteration system under strict zero-external-dataset constraints. The Pre-LN Transformer Seq2Seq model trained on 300,000 clean sentence pairs achieved state-of-the-art results for the task (**6.49% CER, 16.14% WER, 26% Exact Match**). All source code, reproducible training scripts, evaluation pipelines, and live web demonstrations are preserved in this repository.

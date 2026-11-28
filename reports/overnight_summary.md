# Complete Transliteration Experimental Report

## Summary Comparison Table

| Rank | Model Name | Architecture | Representation | Epochs | Parameters | Best CER (%) ↓ | Best WER (%) ↓ | Exact Match (%) ↑ | Val Loss |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **Transformer Deep 2.0 (Champion)** | 4L-256D Transformer (8 heads) | `trainable_char` + PosEnc (Clean/Lower) | 20 | 7,828,309 | **6.49%** | **16.14%** | **26.00%** | **0.1431** |
| 🥈 **#2** | **Transformer Deep (v1)** | 4L-256D Transformer (8 heads) | `trainable_char` + PosEnc | 12 | 6,368,938 | **7.59%** | 20.07% | 20.52% | 0.1902 |
| 🥉 **#3** | **BiLSTM + Bahdanau Attention** | 2L-256D BiLSTM + Bahdanau | `trainable_char` | 8 | 4,204,458 | **8.37%** | 22.63% | 17.38% | 3.0996 |
| **#4** | **Transformer Flagship** | 3L-128D Transformer (4 heads) | `trainable_char` + PosEnc | 15 | 1,572,122 | **8.70%** | 23.56% | 14.75% | 0.2345 |
| **#5** | **Seq2Seq Baseline** | 1L-128D GRU (No Attention) | `one_hot` | 5 | 878,250 | **69.73%** | 117.90% | 0.00% | 3.2121 |

---

## Deliverables & Architecture Overview
- **Primary Model Checkpoint**: [`checkpoints/transformer_300k_20ep/best_model.pt`](file:///home/btngana/btrfs-games/nlp/project/checkpoints/transformer_300k_20ep/best_model.pt)
- **Feature Representations Compared**: Trainable Character Embeddings, One-Hot Vectors, Sinusoidal Positional Encoding.
- **Architectures Compared**: Transformer Seq2Seq vs. BiLSTM + Bahdanau Attention vs. Recurrent Seq2Seq.
- **Evaluation Metrics Tracked**: Character Error Rate (CER - official competition rank), Word Error Rate (WER), Exact Match Rate.

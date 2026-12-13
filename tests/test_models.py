import json
import subprocess
import sys
from pathlib import Path

import torch

from src.models import build_model, count_parameters
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID


def test_transformer_presets_and_param_counts():
    small = build_model("transformer", "small", vocab_size=4000, pad_id=PAD_ID)
    base = build_model("transformer", "base", vocab_size=4000, pad_id=PAD_ID)
    n_small = count_parameters(small)
    n_base = count_parameters(base)
    assert 6_500_000 <= n_small <= 8_500_000, f"Unexpected small params: {n_small}"
    assert 35_000_000 <= n_base <= 42_000_000, f"Unexpected base params: {n_base}"


def test_transformer_forward_and_decoding():
    model = build_model("transformer", "small", vocab_size=128, pad_id=PAD_ID)
    src = torch.tensor([[5, 6, 7, EOS_ID, PAD_ID], [8, 9, 10, 11, EOS_ID]], dtype=torch.long)
    tgt_in = torch.tensor([[BOS_ID, 12, 13, 14], [BOS_ID, 15, 16, PAD_ID]], dtype=torch.long)

    logits = model(src, tgt_in)
    assert logits.shape == (2, 4, 128)

    greedy = model.greedy_decode(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=6)
    assert len(greedy) == 2
    assert all(1 <= len(seq) <= 6 for seq in greedy)

    beam = model.beam_decode(src, bos_id=BOS_ID, eos_id=EOS_ID, beam_size=3, max_new_tokens=6)
    assert len(beam) == 2
    assert all(1 <= len(seq) <= 6 for seq in beam)


def test_kaggle_notebook_generator(tmp_path: Path):
    out_nb = tmp_path / "test_kaggle.ipynb"
    subprocess.run(
        [
            sys.executable,
            "scripts/make_kaggle_notebook.py",
            "--model", "transformer",
            "--size", "base",
            "--tokenizer", "sp_bpe_4k.model",
            "--out", str(out_nb),
        ],
        check=True,
    )
    nb = json.loads(out_nb.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "bedosaber77/nlp-dataset-cmp27" in joined
    assert "--size base" in joined
    assert "--sampling-alpha 0.1" in joined


def test_transformer_v2_presets_and_param_counts():
    small_v2 = build_model("transformer_v2", "small", vocab_size=2000, pad_id=PAD_ID)
    n_small = count_parameters(small_v2)
    assert 7_500_000 <= n_small <= 9_500_000, f"Unexpected small_v2 params: {n_small}"
    cfg = small_v2.cfg.to_dict()
    assert cfg["enc_layers"] == 6 and cfg["dec_layers"] == 3
    assert cfg["pos_enc"] == "rope" and cfg["ffn"] == "swiglu" and cfg["norm"] == "rmsnorm"


def test_transformer_v2_forward_and_kv_cache_equivalence():
    torch.manual_seed(0)
    model = build_model("transformer_v2", "small", vocab_size=128, pad_id=PAD_ID)
    model.eval()
    src = torch.tensor([[5, 6, 7, EOS_ID, PAD_ID], [8, 9, 10, 11, EOS_ID]], dtype=torch.long)
    tgt_in = torch.tensor([[BOS_ID, 12, 13, 14], [BOS_ID, 15, 16, PAD_ID]], dtype=torch.long)

    logits = model(src, tgt_in)
    assert logits.shape == (2, 4, 128)

    # Verify KV-cached greedy_decode matches uncached step-by-step full forward pass identically
    cached_greedy = model.greedy_decode(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=8)

    with torch.no_grad():
        memory, src_pad_mask = model.encode(src)
        ys = torch.full((2, 1), BOS_ID, dtype=torch.long)
        finished = torch.zeros(2, dtype=torch.bool)
        for _ in range(8):
            h, _ = model.decode_hidden(ys, memory, src_pad_mask, use_cache=False)
            nxt = model.lm_head(h[:, -1, :]).argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt.eq(EOS_ID)
            if finished.all():
                break
        uncached_greedy = ys[:, 1:].tolist()

    assert cached_greedy == uncached_greedy, f"KV-cache mismatch: {cached_greedy} vs {uncached_greedy}"

    beam = model.beam_decode(src, bos_id=BOS_ID, eos_id=EOS_ID, beam_size=3, max_new_tokens=8)
    assert len(beam) == 2
    assert all(1 <= len(seq) <= 8 for seq in beam)


def test_kaggle_notebook_generator_v2(tmp_path: Path):
    out_nb = tmp_path / "test_kaggle_v2.ipynb"
    subprocess.run(
        [
            sys.executable,
            "scripts/make_kaggle_notebook.py",
            "--model", "transformer_v2",
            "--size", "small",
            "--tokenizer", "sp_unigram_2k.model",
            "--sp-vocab", "2000",
            "--strict-pure",
            "--normalize-train-digits",
            "--data-dir", "data/v2_pure",
            "--configs-dir", "configs/v2_pure",
            "--out", str(out_nb),
        ],
        check=True,
    )
    nb = json.loads(out_nb.read_text(encoding="utf-8"))
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "--model transformer_v2" in joined
    assert "--sp-vocab 2000" in joined
    assert "--strict-pure" in joined
    assert "_bundle.zip" in joined


def test_init_from_vocab_extension(tmp_path: Path):
    from scripts.train import load_init_weights

    old_m = build_model("transformer_v2", "small", vocab_size=198, pad_id=PAD_ID)
    ckpt_p = tmp_path / "old.pt"
    torch.save({"model_state": old_m.state_dict()}, ckpt_p)

    new_m = build_model("transformer_v2", "small", vocab_size=206, pad_id=PAD_ID)
    load_init_weights(new_m, ckpt_p, torch.device("cpu"))

    assert torch.equal(new_m.embed.weight[:198], old_m.embed.weight)
    assert new_m.lm_head.weight.data_ptr() == new_m.embed.weight.data_ptr()
    src = torch.tensor([[5, 6, 200, EOS_ID]], dtype=torch.long)
    tgt = torch.tensor([[BOS_ID, 201, 202]], dtype=torch.long)
    assert new_m(src, tgt).shape == (1, 3, 206)

    base_v2 = build_model("transformer_v2", "base", vocab_size=206, pad_id=PAD_ID)
    n_base = count_parameters(base_v2)
    assert 38_000_000 <= n_base <= 44_000_000, f"Unexpected base_v2 char params: {n_base}"


def test_transformer_v2_beam_nbest_and_scoring():
    from collections import Counter
    from src.reranker import score_candidates_seq2seq
    from src.tokenizers import CharTokenizer

    tok = CharTokenizer.build(Counter("ezayak ya sa7by إزيك يا صاحبي"), min_freq=1)
    model = build_model("transformer_v2", "small", vocab_size=tok.vocab_size, pad_id=PAD_ID)
    model.eval()

    src_ids = torch.tensor(
        [tok.encode("ezayak", add_bos=False, add_eos=True)],
        dtype=torch.long,
    )
    top1 = model.beam_decode(src_ids, bos_id=BOS_ID, eos_id=EOS_ID, beam_size=3, max_new_tokens=10, return_nbest=False)
    nbest = model.beam_decode(src_ids, bos_id=BOS_ID, eos_id=EOS_ID, beam_size=3, max_new_tokens=10, return_nbest=True)
    assert len(nbest) == 1 and len(nbest[0]) == 3
    assert nbest[0][0][1] == top1[0]
    assert nbest[0][0][0] >= nbest[0][1][0] >= nbest[0][2][0]

    s_fwd = score_candidates_seq2seq(
        model, tok, ["ezayak", "ezayak"], ["إزيك", "يا"], torch.device("cpu"), reverse_target=False, fp16=False
    )
    s_rev = score_candidates_seq2seq(
        model, tok, ["ezayak", "ezayak"], ["إزيك", "يا"], torch.device("cpu"), reverse_target=True, fp16=False
    )
    assert len(s_fwd) == 2 and len(s_rev) == 2
    assert all(isinstance(v, float) and v <= 0.0 for v in s_fwd + s_rev)


def test_bilstm_ctc_loss_and_decode():
    model = build_model("bilstm_ctc", "base", vocab_size=203, pad_id=PAD_ID)
    n_params = count_parameters(model)
    assert 5_500_000 <= n_params <= 7_500_000, f"Unexpected BiLSTM-CTC base params: {n_params}"

    src = torch.tensor([[5, 6, 7, 8, 9, EOS_ID], [5, 6, 7, EOS_ID, PAD_ID, PAD_ID]], dtype=torch.long)
    tgt = torch.tensor([[BOS_ID, 10, 11, 12, EOS_ID], [BOS_ID, 10, 11, EOS_ID, PAD_ID]], dtype=torch.long)
    loss = model.ctc_loss(src, tgt, eos_id=EOS_ID)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    preds = model.greedy_decode(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=32)
    assert len(preds) == 2 and all(seq[-1] == EOS_ID for seq in preds)

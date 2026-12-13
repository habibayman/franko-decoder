from src.metrics import compute_metrics
from src.preprocessing import (
    chunk_long_line,
    clean_tgt_line,
    line_passes_filters,
    normalize_eastern_digits,
    preprocess_src_line,
    rejoin_doc_from_chunks,
    rejoin_doc_preserving_layout,
    split_doc_into_chunks,
    split_doc_preserving_layout,
    strip_tashkeel_and_tatweel,
)


def test_preprocess_src_line_rules():
    raw = "  \ufeffIFAW\t3’areeb،  ezayak؟  “hello” 2024\u200b  "
    out = preprocess_src_line(raw)
    # Preserves casing, digits, curly double quotes; unifies Arabic punct & curly apostrophe
    assert out == "IFAW 3'areeb, ezayak? “hello” 2024"


def test_layout_roundtrip():
    doc = "line one\n\n  line two  \n\n\nline three"
    lines, layout = split_doc_preserving_layout(doc)
    assert lines == ["line one", "line two", "line three"]
    rejoined = rejoin_doc_preserving_layout(["سطر 1", "سطر 2", "سطر 3"], layout)
    assert rejoined == "سطر 1\n\nسطر 2\n\n\nسطر 3"


def test_line_filters():
    # Clean long line (ratio = 0.80)
    src_long = "ana 3ayez aroo7 el gam3a bokra ma3 so7aby 3ashan nzakr lelemte7an"
    tgt_long = "أنا عايز أروح الجامعة بكرة مع صحابي عشان نذاكر للامتحان"
    ok, reason = line_passes_filters(src_long, tgt_long)
    assert ok and reason == "ok"

    # Arabic letter in Franco -> reject
    ok, reason = line_passes_filters("ana 3ayez أروح el gam3a", "أنا عايز أروح الجامعة")
    assert not ok and reason == "ar_letter"

    # Long line below 0.70 -> reject
    ok, reason = line_passes_filters("a" * 100, "ب" * 65)
    assert not ok and reason == "char_ratio_long"

    # Short line at 1.15 -> accept
    ok, reason = line_passes_filters("w) 17.51 gm / 2.2 cm3", "و) 17.51 جم ÷ 2.2 سم مكعب")
    assert ok and reason == "ok"


def test_strip_tashkeel_and_tatweel():
    raw = "  تقرِيبًا جِدًّا — الـسلامُ عَلَيْكُمْ إزّيك يا أستاذة  "
    assert strip_tashkeel_and_tatweel(raw).strip() == "تقريبا جدا — السلام عليكم إزيك يا أستاذة"
    assert clean_tgt_line(raw) == "تقريبا جدا — السلام عليكم إزيك يا أستاذة"


def test_compute_metrics_exact():
    refs = ["أنا عايز أروح", "إزيك"]
    preds = ["أنا عايز أروح", "ازيك"]  # 1 char edit out of (13 + 4) = 17 chars; 1 word edit out of 4
    m = compute_metrics(preds, refs)
    assert m["n_docs"] == 2
    assert m["total_char_edits"] == 1
    assert m["total_ref_chars"] == 17
    assert abs(m["cer"] - 1 / 17) < 1e-9
    assert abs(m["wer"] - 1 / 4) < 1e-9
    assert abs(m["exact_match"] - 0.5) < 1e-9


def test_strict_pure_filters_and_digit_norm():
    src = "ana 3ayez aroo7 el gam3a bokra ma3 so7aby 3ashan nzakr lelemte7an"
    tgt = "أنا عايز أروح الجامعة بكرة مع صحابي عشان نذاكر للامتحان"
    ok, reason = line_passes_filters(src, tgt, strict_pure=True)
    assert ok and reason == "ok"

    # Any Latin in Arabic target -> reject in strict_pure mode
    ok, reason = line_passes_filters("ana bastakhdem OpenJDK kol youm", "أنا بستخدم OpenJDK كل يوم", strict_pure=True)
    assert not ok and reason == "latin_in_tgt"

    # URL -> reject in strict_pure mode
    ok, reason = line_passes_filters("shouf https://example.com hena", "شوف الرابط هنا ده كويس", strict_pure=True)
    assert not ok and reason == "url"

    # Other script -> reject in strict_pure mode
    ok, reason = line_passes_filters("ana b7eb Москва gedan", "أنا بحب موسكو جدا جدا", strict_pure=True)
    assert not ok and reason == "other_script"

    # Eastern Arabic digits -> Western digits (preserving Arabic text & hamzas)
    assert normalize_eastern_digits("سنة ٢٠٢٤ فيها ١٢ شهر و ٣٦٦ يوم") == "سنة 2024 فيها 12 شهر و 366 يوم"


def test_lossless_long_line_chunking():
    # Multi-sentence long paragraph + blank lines + unbroken token
    para = (
        "ana 3ayez aroo7 el gam3a bokra badry gedan 3ashan 3andy mo7adra mohema. "
        "ba3d keda hanet2abel ma3 so7aby fe el maktaba, w ne5alas el mashroo3 el gdeed! "
        "hal enta gay ma3ana wala la? "
        + " ".join(f"kelma{i}" for i in range(60))
    )
    chunks, seps = chunk_long_line(para, max_chars=120)
    assert len(chunks) >= 4
    assert all(len(c) <= 120 for c in chunks)
    assert "".join(c + s for c, s in zip(chunks, seps)) == para

    # Full doc roundtrip preserving blank lines and intra-line chunks
    doc = f"{para}\n\nshort line\n\n\n{'x' * 260}"
    doc_chunks, layout = split_doc_into_chunks(doc, max_chunk_chars=120)
    assert rejoin_doc_from_chunks(doc_chunks, layout) == doc

    # max_chunk_chars=0 disables chunking
    unchunked, layout0 = split_doc_into_chunks(doc, max_chunk_chars=0)
    assert len(unchunked) == 3
    assert rejoin_doc_from_chunks(unchunked, layout0) == doc


def test_reverse_target_dataset_and_decode():
    from collections import Counter
    from scripts.train import _decode_pred_ids
    from src.dataset import StreamingBucketedDataset
    from src.tokenizers import BOS_ID, CharTokenizer, EOS_ID, PAD_ID

    src_text = "ezayak ya sa7by"
    tgt_text = "إزيك يا صاحبي"
    tok = CharTokenizer.build(Counter(src_text + tgt_text), min_freq=1)
    ds_fwd = StreamingBucketedDataset("unused.jsonl", tok, keep_tashkeel=True, reverse_target=False)
    ds_rev = StreamingBucketedDataset("unused.jsonl", tok, keep_tashkeel=True, reverse_target=True)

    _, fwd_ids = ds_fwd._encode_pair(src_text, tgt_text)
    _, rev_ids = ds_rev._encode_pair(src_text, tgt_text)
    assert rev_ids[0] == BOS_ID and rev_ids[-1] == EOS_ID
    assert rev_ids[1:-1] == fwd_ids[1:-1][::-1]

    # Simulate greedy_decode output: inner reversed IDs + EOS + trailing PAD
    sim_pred = rev_ids[1:] + [PAD_ID, PAD_ID]
    assert _decode_pred_ids(tok, sim_pred, reverse_target=True) == tgt_text


def test_bidir_reranker_features_and_cv():
    from src.reranker import (
        build_bidir_features,
        filter_candidate_indices,
        fit_gbdt_cv,
        make_doc_folds,
        predict_reranked_chunks,
    )

    rows = []
    for doc_i in range(10):
        rows.append({
            "doc_id": f"doc_{doc_i}",
            "src": "ezayak ya sa7by",
            "ref": "إزيك يا صاحبي",
            "cands": ["ازيك يا صحبي", "إزيك يا صاحبي", "ازيك يا صاحبي"],
            "l2r": [-0.15, -0.18, -0.30],
            "r2l": [-0.28, -0.12, -0.25],
            "l2r_rank": [0, 1, 2],
            "r2l_rank": [1, 0, -1],
        })
    idx = filter_candidate_indices(rows[0], l2r_beam=2, r2l_beam=1)
    assert idx == [0, 1]
    feats = build_bidir_features(rows[0], idx)
    assert feats.shape == (2, 34)

    folds = make_doc_folds([r["doc_id"] for r in rows], n_folds=2, seed=42)
    assert set(folds[0]).isdisjoint(set(folds[1]))
    model, cfg, cv_cer = fit_gbdt_cv(
        rows, folds, l2r_beam=2, r2l_beam=2,
        grid=[dict(loss="squared_error", max_iter=20, learning_rate=0.1, max_leaf_nodes=7, l2_regularization=1.0)],
    )
    preds = predict_reranked_chunks(model, rows, l2r_beam=2, r2l_beam=2)
    assert len(preds) == len(rows)
    assert cv_cer >= 0.0

    # Verify 3-judge (with CTC) produces 43 features and keeps CTC-only candidate
    from collections import Counter
    import torch
    from src.models import build_model
    from src.reranker import score_candidates_ctc
    from src.tokenizers import CharTokenizer, PAD_ID

    tok = CharTokenizer.build(Counter("ezayak ya sa7by إزيك يا صاحبي"), min_freq=1)
    ctc_m = build_model("bilstm_ctc", "small", vocab_size=tok.vocab_size, pad_id=PAD_ID)
    ctc_sc = score_candidates_ctc(ctc_m, tok, ["ezayak ya sa7by"], [rows[0]["cands"]], torch.device("cpu"), fp16=False)
    assert len(ctc_sc) == 1 and len(ctc_sc[0]) == 3
    row3 = {**rows[0], "ctc": ctc_sc[0], "is_ctc": [0, 0, 1]}
    idx3 = filter_candidate_indices(row3, l2r_beam=1, r2l_beam=1)
    assert 2 in idx3
    assert build_bidir_features(row3, idx3).shape == (len(idx3), 43)

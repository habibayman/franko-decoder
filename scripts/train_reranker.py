"""
Train & evaluate the bidirectional L2R + R2L GBDT reranker offline on cached candidates.
Ablates multiple (l2r_beam, r2l_beam) combos (default: 5,1 | 5,2 | 4,4 | 5,4) under BOTH:
  1) Strict 2,000-train / 1,000-untouched-holdout document split (+ paired bootstrap 95% CI)
  2) 5-fold document-grouped out-of-fold CV across all 3,000 docs (+ paired bootstrap 95% CI)
Refits the winning config on all 3,000 dev docs and saves reranker_l2r_r2l.pkl.

Usage:
  .venv/bin/python scripts/train_reranker.py \
      --candidates outputs/bidir_reranker/candidates_l2r5_r2l4.jsonl \
      --dev-file data/v2_pure/dev_docs.jsonl \
      --out-dir outputs/bidir_reranker \
      --combos 5,1 5,2 4,4 5,4
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import split_doc_into_chunks, strip_tashkeel_and_tatweel
from src.reranker import (
    fit_gbdt_cv,
    make_doc_folds,
    paired_bootstrap_cer,
    predict_reranked_chunks,
    rejoin_and_evaluate_docs,
)


def _baseline_top1_chunks(rows: list[dict], rank_key: str) -> list[str]:
    out = []
    for r in rows:
        ranks = r[rank_key]
        best_j = 0
        for j, rk in enumerate(ranks):
            if rk == 0:
                best_j = j
                break
        out.append(r["cands"][best_j])
    return out


def _eval_subset(
    docs: list[dict],
    doc_layouts: list[tuple[int, int, list]],
    chunk_preds: list[str],
    base_chunk_preds: list[str],
    doc_id_set: set[str],
) -> dict:
    sub_docs = []
    sub_layouts = []
    sub_preds = []
    sub_base = []
    for doc, (s, e, layout) in zip(docs, doc_layouts):
        if str(doc["ID"]) not in doc_id_set:
            continue
        ns = len(sub_preds)
        sub_preds.extend(chunk_preds[s:e])
        sub_base.extend(base_chunk_preds[s:e])
        sub_docs.append(doc)
        sub_layouts.append((ns, len(sub_preds), layout))

    raw_m, raw_pred_docs = rejoin_and_evaluate_docs(sub_docs, sub_layouts, sub_preds, keep_tashkeel=True)
    raw_b, raw_base_docs = rejoin_and_evaluate_docs(sub_docs, sub_layouts, sub_base, keep_tashkeel=True)
    str_m, _ = rejoin_and_evaluate_docs(sub_docs, sub_layouts, sub_preds, keep_tashkeel=False)
    str_b, _ = rejoin_and_evaluate_docs(sub_docs, sub_layouts, sub_base, keep_tashkeel=False)
    refs_raw = [d["Egyptian"] for d in sub_docs]
    boot = paired_bootstrap_cer(raw_pred_docs, raw_base_docs, refs_raw, n_boot=1000, seed=42)
    return {
        "n_docs": len(sub_docs),
        "raw_cer_pct": round(raw_m["cer"] * 100, 4),
        "raw_macro_cer_pct": round(raw_m["macro_cer"] * 100, 4),
        "raw_wer_pct": round(raw_m["wer"] * 100, 4),
        "stripped_cer_pct": round(str_m["cer"] * 100, 4),
        "stripped_wer_pct": round(str_m["wer"] * 100, 4),
        "base_l2r_raw_cer_pct": round(raw_b["cer"] * 100, 4),
        "base_l2r_stripped_cer_pct": round(str_b["cer"] * 100, 4),
        "bootstrap_vs_l2r_raw": boot,
        "pred_docs": raw_pred_docs,
        "doc_ids": [str(d["ID"]) for d in sub_docs],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--dev-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--combos", nargs="+", default=["5,1", "5,2", "4,4", "5,4"],
                    help="List of l2r_beam,r2l_beam combos to ablate")
    ap.add_argument("--max-chunk-chars", type=int, default=400)
    ap.add_argument("--holdout-docs", type=int, default=1000,
                    help="Number of untouched holdout docs for strict train/holdout check")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    with open(args.candidates, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    cand_doc_ids = {str(r["doc_id"]) for r in rows}
    docs: list[dict] = []
    doc_layouts: list[tuple[int, int, list]] = []
    pos = 0
    with open(args.dev_file, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            if str(d["ID"]) not in cand_doc_ids:
                continue
            chunks, layout = split_doc_into_chunks(d["Franco"], max_chunk_chars=args.max_chunk_chars)
            docs.append(d)
            doc_layouts.append((pos, pos + len(chunks), layout))
            pos += len(chunks)

    assert pos == len(rows), f"Chunk count mismatch: dev_file produced {pos} chunks vs {len(rows)} candidate rows"

    all_doc_ids = [str(d["ID"]) for d in docs]
    rng = random.Random(args.seed)
    shuffled_docs = list(all_doc_ids)
    rng.shuffle(shuffled_docs)
    n_hold = min(args.holdout_docs, max(1, len(shuffled_docs) // 3))
    holdout_set = set(shuffled_docs[:n_hold])
    train_2k_set = set(shuffled_docs[n_hold:])

    aligned_all = [r for r in rows if r.get("is_aligned_line") and r.get("ref") is not None]
    aligned_2k = [r for r in aligned_all if str(r["doc_id"]) in train_2k_set]
    base_l2r_chunks = _baseline_top1_chunks(rows, "l2r_rank")
    base_r2l_chunks = _baseline_top1_chunks(rows, "r2l_rank")

    # Quick baseline check across all docs
    m_l2r_all, _ = rejoin_and_evaluate_docs(docs, doc_layouts, base_l2r_chunks, keep_tashkeel=True)
    m_r2l_all, _ = rejoin_and_evaluate_docs(docs, doc_layouts, base_r2l_chunks, keep_tashkeel=True)
    print(
        f"Loaded {len(docs):,} docs ({len(rows):,} chunks; {len(aligned_all):,} aligned lines) | "
        f"Strict split: {len(train_2k_set):,} train / {len(holdout_set):,} untouched holdout\n"
        f"Baselines (all {len(docs):,} docs, raw CER): L2R={m_l2r_all['cer']*100:.4f}% | R2L={m_r2l_all['cer']*100:.4f}%",
        flush=True,
    )

    combos = [tuple(int(x) for x in c.split(",")) for c in args.combos]
    folds_2k = make_doc_folds(list(train_2k_set), n_folds=args.n_folds, seed=args.seed)
    folds_all = make_doc_folds(all_doc_ids, n_folds=args.n_folds, seed=args.seed)

    report_combos = []
    best_combo = None
    best_hold_cer = float("inf")
    best_oof_preds = None

    print("\n=== BEAM COMBO ABLATION ===", flush=True)
    for l2r_b, r2l_b in combos:
        tc = time.time()
        # 1. Strict 2,000 / 1,000 split (tune + fit ONLY on train_2k_set)
        model_2k, cfg_2k, cv2k_line_cer = fit_gbdt_cv(aligned_2k, folds_2k, l2r_beam=l2r_b, r2l_beam=r2l_b)
        preds_2k_all = predict_reranked_chunks(model_2k, rows, l2r_beam=l2r_b, r2l_beam=r2l_b)
        hold_res = _eval_subset(docs, doc_layouts, preds_2k_all, base_l2r_chunks, holdout_set)

        # 2. 5-fold out-of-fold CV across ALL docs (using cfg_2k per fold to avoid leakage)
        oof_chunks = [""] * len(rows)
        for fold_docs in folds_all:
            val_set = set(fold_docs)
            tr_rows = [r for r in aligned_all if str(r["doc_id"]) not in val_set]
            val_indices = [i for i, r in enumerate(rows) if str(r["doc_id"]) in val_set]
            val_rows = [rows[i] for i in val_indices]
            fold_model, _, _ = fit_gbdt_cv(
                tr_rows, [fold_docs], l2r_beam=l2r_b, r2l_beam=r2l_b, grid=[cfg_2k]
            )
            fold_preds = predict_reranked_chunks(fold_model, val_rows, l2r_beam=l2r_b, r2l_beam=r2l_b)
            for idx_i, p_str in zip(val_indices, fold_preds):
                oof_chunks[idx_i] = p_str

        oof_res = _eval_subset(docs, doc_layouts, oof_chunks, base_l2r_chunks, set(all_doc_ids))

        entry = {
            "l2r_beam": l2r_b,
            "r2l_beam": r2l_b,
            "gbdt_cfg": cfg_2k,
            "strict_holdout": {k: v for k, v in hold_res.items() if k not in ("pred_docs", "doc_ids")},
            "oof_all_docs": {k: v for k, v in oof_res.items() if k not in ("pred_docs", "doc_ids")},
        }
        report_combos.append(entry)

        hb = hold_res["bootstrap_vs_l2r_raw"]
        ob = oof_res["bootstrap_vs_l2r_raw"]
        print(
            f"  ({l2r_b},{r2l_b}) | "
            f"Holdout({hold_res['n_docs']}): {hold_res['raw_cer_pct']:.4f}% "
            f"({hb['diff_pts']:+.4f} pts [{hb['ci95_lo_pts']:+.4f}, {hb['ci95_hi_pts']:+.4f}]) | "
            f"5-fold OOF({oof_res['n_docs']}): {oof_res['raw_cer_pct']:.4f}% raw / {oof_res['stripped_cer_pct']:.4f}% str "
            f"({ob['diff_pts']:+.4f} pts [{ob['ci95_lo_pts']:+.4f}, {ob['ci95_hi_pts']:+.4f}]) "
            f"in {time.time() - tc:.1f}s",
            flush=True,
        )

        if hold_res["raw_cer_pct"] < best_hold_cer:
            best_hold_cer = hold_res["raw_cer_pct"]
            best_combo = entry
            best_oof_preds = list(zip(oof_res["doc_ids"], oof_res["pred_docs"]))

    # Refit winning combo on ALL 3,000 dev docs for test-time inference
    win_l2r = best_combo["l2r_beam"]
    win_r2l = best_combo["r2l_beam"]
    final_model, final_cfg, final_cv_cer = fit_gbdt_cv(
        aligned_all, folds_all, l2r_beam=win_l2r, r2l_beam=win_r2l
    )

    pkl_path = out_dir / "reranker_l2r_r2l.pkl"
    payload = {
        "model": final_model,
        "l2r_beam": win_l2r,
        "r2l_beam": win_r2l,
        "gbdt_cfg": final_cfg,
        "n_train_docs": len(docs),
        "n_train_aligned_lines": len(aligned_all),
        "max_chunk_chars": args.max_chunk_chars,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)

    oof_path = out_dir / "dev_oof_preds.jsonl"
    with open(oof_path, "w", encoding="utf-8") as f:
        for doc_id, pred_doc in best_oof_preds:
            f.write(json.dumps({"ID": doc_id, "prediction": pred_doc}, ensure_ascii=False) + "\n")

    report = {
        "winner": best_combo,
        "final_refit_cfg": final_cfg,
        "final_refit_5fold_aligned_line_cer_pct": round(final_cv_cer * 100, 4),
        "all_combos": report_combos,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_path = out_dir / "reranker_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\nWinner: (l2r_beam={win_l2r}, r2l_beam={win_r2l}) | "
        f"Saved {pkl_path}, {oof_path}, and {report_path} in {time.time() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

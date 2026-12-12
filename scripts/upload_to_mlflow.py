"""
Upload finished franko-decoder runs (outputs/*/) to the team MLflow server,
matching the team's schema (tags, params, metrics, Markdown run notes, and
uploading best.pt + tokenizer under artifacts/model/).

Usage:
  .venv/bin/python scripts/upload_to_mlflow.py --dry-run
  .venv/bin/python scripts/upload_to_mlflow.py --replace
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import compute_metrics
from src.preprocessing import strip_tashkeel_and_tatweel

DEFAULT_RUN_DIRS = [
    "outputs/og_transV2_rope_swiglu_17.8M_char_pure",
    "outputs/og_transV2_rope_swiglu_18.5M_uni2k_pure",
    "outputs/og_transV2_rope_swiglu_8.1M_char_pure",
    "outputs/og_transV2_rope_swiglu_8.5M_uni2k_pure",
    "outputs/og_transV1_vanilla_6.8M_uni2k_pure",
    "outputs/og_transV1_vanilla_39.8M_bpe4k_v1",
]

RUN_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "og_transV2_rope_swiglu_17.8M_char_pure": {
        "group": "architecture & representation study",
        "model_type": "transformer_v2",
        "embedding_type": "shared_char",
        "input_unit": "char",
        "is_champion": "true",
        "input_representation": "Shared character-level vocabulary (198 chars, min_freq=20, zero subword bias)",
        "model_architecture": "Pre-RMSNorm Seq2Seq Transformer V2 (medium): 6-layer encoder + 3-layer decoder (d_model=384, 6 heads, SwiGLU d_ff=1024, RoPE on self-attn, tied embeddings, KV-cached decoding, 17.78M params)",
        "preprocessing": "v2_pure: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; drop pairs with Arabic in Franco, ANY Latin in Egyptian, other scripts, or URLs; train-only Eastern->Western digit norm (0-9); dev targets raw (tashkeel/tatweel stripped at eval)",
        "training": "AdamW lr 5e-4, 3k warmup + cosine decay, fp16, grad-clip 1.0, dropout 0.05, label smoothing 0.05, max_seq_len=512, ~36k char-tok/step, 75k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6) with lossless 250-char long-line chunking",
        "data": "4,000,206 strict pure-script aligned training lines (from 460,834 docs); 3,000 pure held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw dev docs (4.61M chars) with lossless chunking; Corpus CER is the ranking metric",
    },
    "og_transV2_rope_swiglu_18.5M_uni2k_pure": {
        "group": "architecture & scaling study",
        "model_type": "transformer_v2",
        "embedding_type": "shared_unigram_2k",
        "input_unit": "subword",
        "is_champion": "false",
        "input_representation": "Shared SentencePiece Unigram 2,000-vocab (identity norm, split_digits, byte_fallback, subword sampling alpha=0.1)",
        "model_architecture": "Pre-RMSNorm Seq2Seq Transformer V2 (medium): 6-layer encoder + 3-layer decoder (d_model=384, 6 heads, SwiGLU d_ff=1024, RoPE on self-attn, tied embeddings, KV-cached decoding, 18.47M params)",
        "preprocessing": "v2_pure: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; drop pairs with Arabic in Franco, ANY Latin in Egyptian, other scripts, or URLs; train-only Eastern->Western digit norm (0-9); dev targets raw (tashkeel/tatweel stripped at eval)",
        "training": "AdamW lr 5e-4, 2.5k warmup + cosine decay, fp16, grad-clip 1.0, label smoothing 0.1, ~36k tok/step, 50k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6) with lossless 250-char long-line chunking",
        "data": "4,000,206 strict pure-script aligned training lines (from 460,834 docs); 3,000 pure held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw dev docs (4.61M chars) with lossless chunking; Corpus CER is the ranking metric",
    },
    "og_transV2_rope_swiglu_8.1M_char_pure": {
        "group": "representation study",
        "model_type": "transformer_v2",
        "embedding_type": "shared_char",
        "input_unit": "char",
        "is_champion": "false",
        "input_representation": "Shared character-level vocabulary (~150 chars, min_freq=20, zero subword bias)",
        "model_architecture": "Pre-RMSNorm Seq2Seq Transformer V2 (small): 6-layer encoder + 3-layer decoder (d_model=256, 4 heads, SwiGLU d_ff=704, RoPE on self-attn, tied embeddings, KV-cached decoding, 8.07M params)",
        "preprocessing": "v2_pure: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; drop pairs with Arabic in Franco, ANY Latin in Egyptian, other scripts, or URLs; train-only Eastern->Western digit norm (0-9); dev targets raw (tashkeel/tatweel stripped at eval)",
        "training": "AdamW lr 5e-4, 2.5k warmup + cosine decay, fp16, grad-clip 1.0, label smoothing 0.1, max_seq_len=512, ~36k char-tok/step, 50k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6) with lossless 250-char long-line chunking",
        "data": "4,000,206 strict pure-script aligned training lines (from 460,834 docs); 3,000 pure held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw dev docs (4.61M chars) with lossless chunking; Corpus CER is the ranking metric",
    },
    "og_transV2_rope_swiglu_8.5M_uni2k_pure": {
        "group": "architecture & pure-script study",
        "model_type": "transformer_v2",
        "embedding_type": "shared_unigram_2k",
        "input_unit": "subword",
        "is_champion": "false",
        "input_representation": "Shared SentencePiece Unigram 2,000-vocab (identity norm, split_digits, byte_fallback, subword sampling alpha=0.1)",
        "model_architecture": "Pre-RMSNorm Seq2Seq Transformer V2: 6-layer encoder + 3-layer decoder (d_model=256, 4 heads, SwiGLU d_ff=704, RoPE on self-attn, tied embeddings, KV-cached decoding, 8.53M params)",
        "preprocessing": "v2_pure: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; drop pairs with Arabic in Franco, ANY Latin in Egyptian, other scripts, or URLs; train-only Eastern->Western digit norm (0-9); dev targets raw (tashkeel/tatweel stripped at eval)",
        "training": "AdamW lr 5e-4, 2k warmup + cosine decay, fp16, grad-clip 1.0, label smoothing 0.1, ~32k tok/step, 40k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6) with lossless 250-char long-line chunking",
        "data": "4,000,206 strict pure-script aligned training lines (from 460,834 docs); 3,000 pure held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw dev docs (4.61M chars) with lossless chunking; Corpus CER is the ranking metric",
    },
    "og_transV1_vanilla_6.8M_uni2k_pure": {
        "group": "architecture & pure-script study",
        "model_type": "transformer",
        "embedding_type": "shared_unigram_2k",
        "input_unit": "subword",
        "is_champion": "false",
        "input_representation": "Shared SentencePiece Unigram 2,000-vocab (identity norm, split_digits, byte_fallback, subword sampling alpha=0.1)",
        "model_architecture": "Pre-LN Seq2Seq Transformer V1: 4-layer encoder + 3-layer decoder (d_model=256, 4 heads, GELU d_ff=1024, Sinusoidal PE, tied embeddings, 6.83M params)",
        "preprocessing": "v2_pure: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; drop pairs with Arabic in Franco, ANY Latin in Egyptian, other scripts, or URLs; train-only Eastern->Western digit norm (0-9); dev targets raw (tashkeel/tatweel stripped at eval)",
        "training": "AdamW lr 5e-4, 2k warmup + cosine decay, fp16, grad-clip 1.0, label smoothing 0.1, ~32k tok/step, 40k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6) with lossless 250-char long-line chunking",
        "data": "4,000,206 strict pure-script aligned training lines (from 460,834 docs); 3,000 pure held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw dev docs (4.61M chars) with lossless chunking; Corpus CER is the ranking metric",
    },
    "og_transV1_vanilla_39.8M_bpe4k_v1": {
        "group": "representation study",
        "model_type": "transformer",
        "embedding_type": "shared_bpe_4k",
        "input_unit": "subword",
        "is_champion": "false",
        "input_representation": "Shared SentencePiece BPE 4,000-vocab (identity norm, split_digits, byte_fallback, BPE-dropout p=0.1)",
        "model_architecture": "Pre-LN Seq2Seq Transformer V1: 6-layer encoder + 4-layer decoder (d_model=512, 8 heads, GELU d_ff=2048, Sinusoidal PE, tied embeddings, 39.83M params)",
        "preprocessing": "v1: NFC, strip zero-width/CR, unify Arabic punct, preserve case & digits; keep Latin acronyms in targets; length/word-ratio alignment filters",
        "training": "AdamW lr 5e-4, 3k warmup + cosine decay, fp16, grad-clip 1.0, label smoothing 0.1, ~32k tok/step, 40k steps on Kaggle T4",
        "decoding": "Beam search (beam=4, length_penalty=0.6), max_seq_len=384 (no chunking)",
        "data": "4,376,728 aligned training lines (from 460,834 docs); 3,000 held-out dev docs (0 doc overlap)",
        "evaluation": "3,000 full raw v1 dev docs (4.90M chars); Corpus CER is the ranking metric",
    },
}


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_run_metadata(run_dir: Path) -> dict:
    info_path = run_dir / "run_info.json"
    if info_path.is_file():
        return json.loads(info_path.read_text(encoding="utf-8"))

    ckpt_path = run_dir / "best.pt"
    if ckpt_path.is_file():
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = dict(ckpt.get("meta") or {})
        state = ckpt.get("model_state") or {}
        n_params = sum(v.numel() for v in state.values())
        return {
            "model": meta.get("model", "transformer"),
            "size": meta.get("size", "unknown"),
            "n_params": n_params,
            "vocab_size": meta.get("vocab_size"),
            "tokenizer": meta.get("tokenizer"),
            "sampling_alpha": meta.get("sampling_alpha"),
            "max_seq_len": meta.get("max_seq_len"),
            "step": int(ckpt.get("step", 0)),
            "epoch": int(ckpt.get("epoch", 0)),
            "best_cer_pct": round(float(ckpt["best_cer"]) * 100, 4) if "best_cer" in ckpt else None,
            "model_config": meta.get("model_config") or {},
        }
    return {}


def infer_split(run_dir: Path, info: dict) -> tuple[str, Path]:
    name = run_dir.name.lower()
    tok = str(info.get("tokenizer") or "").lower()
    if "v2pure" in name or "v2_pure" in tok or name.endswith("_pure"):
        return "v2_pure", Path("data/v2_pure/dev_docs.jsonl")
    return "v1", Path("data/dev_docs.jsonl")


def infer_repr(run_dir: Path, info: dict) -> str:
    tok = str(info.get("tokenizer") or run_dir.name).lower()
    for key in ("unigram_2k", "unigram_4k", "bpe_4k", "bpe_2k", "char", "word"):
        if key in tok or key.replace("_", "") in tok:
            return key
    return "unknown"


def score_predictions(pred_path: Path, dev_path: Path) -> dict[str, float]:
    refs_by_id: dict[str, str] = {}
    with open(dev_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            refs_by_id[str(r["ID"])] = strip_tashkeel_and_tatweel(r["Egyptian"])

    preds_by_id: dict[str, str] = {}
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds_by_id[str(r["ID"])] = strip_tashkeel_and_tatweel(r["prediction"])

    common = [i for i in refs_by_id if i in preds_by_id]
    m = compute_metrics([preds_by_id[i] for i in common], [refs_by_id[i] for i in common])
    return {
        "cer": float(m["cer"]),
        "wer": float(m["wer"]),
        "final_cer": float(m["cer"]),
        "final_wer": float(m["wer"]),
        "final_exact_match": float(m["exact_match"]),
        "dev_doc_CER": round(float(m["cer"]), 6),
        "dev_doc_macro_CER": round(float(m["macro_cer"]), 6),
        "dev_doc_WER": round(float(m["wer"]), 6),
        "dev_doc_EM": round(float(m["exact_match"]), 6),
        "dev_doc_n": float(m["n_docs"]),
    }


def parse_train_log(log_path: Path) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float, float]]]:
    train_pts: list[tuple[int, float, float]] = []
    eval_pts: list[tuple[int, float, float, float]] = []
    if not log_path.is_file():
        return train_pts, eval_pts
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            step = int(r["step"])
            if "loss" in r:
                train_pts.append((step, float(r["loss"]), float(r.get("lr", 0.0))))
            if "eval_cer_pct" in r:
                eval_pts.append(
                    (
                        step,
                        float(r["eval_cer_pct"]) / 100.0,
                        float(r.get("eval_wer_pct", 0.0)) / 100.0,
                        float(r.get("eval_em_pct", 0.0)) / 100.0,
                    )
                )
    return train_pts, eval_pts


def build_note_markdown(run_name: str, desc: dict[str, str], n_params: int | str) -> str:
    return (
        f"## {run_name}\n\n"
        f"**Group:** {desc.get('group', 'transformer')}\n\n"
        "| | |\n|---|---|\n"
        f"| Input representation | {desc.get('input_representation', '')} |\n"
        f"| Model | {desc.get('model_architecture', '')} |\n"
        f"| Training data | {desc.get('data', '')} |\n"
        f"| Training | {desc.get('training', '')} |\n"
        f"| Decoding | {desc.get('decoding', '')} |\n"
        f"| Evaluation | {desc.get('evaluation', '')} |\n"
        f"| Parameters | {n_params:,} |\n\n" if isinstance(n_params, int) else f"| Parameters | {n_params} |\n\n"
        f"**Preprocessing**\n\n- {desc.get('preprocessing', '')}\n"
    )


def collect_run_payload(run_dir: Path, dev_override: Path | None, include_model: bool) -> dict:
    info = load_run_metadata(run_dir)
    split_name, auto_dev = infer_split(run_dir, info)
    dev_path = dev_override or auto_dev
    repr_name = infer_repr(run_dir, info)
    desc = RUN_DESCRIPTIONS.get(run_dir.name, {})
    n_params = info.get("n_params", "")

    params: dict[str, str] = {
        "model": str(info.get("model", "transformer")),
        "model_type": desc.get("model_type", str(info.get("model", "transformer"))),
        "embedding_type": desc.get("embedding_type", repr_name),
        "input_representation": repr_name,
        "size": str(info.get("size", "unknown")),
        "n_params": str(n_params),
        "vocab_size": str(info.get("vocab_size", "")),
        "tokenizer": Path(str(info.get("tokenizer", ""))).name,
        "sampling_alpha": str(info.get("sampling_alpha", "")),
        "max_seq_len": str(info.get("max_seq_len", "")),
        "max_steps": str(info.get("max_steps", info.get("step", ""))),
        "lr": str(info.get("lr", "0.0005")),
        "keep_case": "True",
        "split": split_name,
    }
    for k, v in (info.get("model_config") or {}).items():
        if k in ("enc_layers", "dec_layers", "d_model", "n_heads", "d_ff", "pos_enc", "ffn", "norm"):
            params[f"cfg_{k}"] = str(v)
    params = {k: v for k, v in params.items() if v not in ("", "None")}

    has_ckpt = (run_dir / "best.pt").is_file()
    tags = {
        "model": str(info.get("model", "transformer")),
        "model_type": desc.get("model_type", str(info.get("model", "transformer"))),
        "embedding_type": desc.get("embedding_type", repr_name),
        "checkpoint_name": run_dir.name,
        "is_champion": desc.get("is_champion", "false"),
        "group": desc.get("group", "transformer"),
        "repr": repr_name,
        "split": split_name,
        "author": os.environ.get("MLFLOW_TRACKING_USERNAME", "omar"),
        "model_uploaded": "true" if (include_model and has_ckpt) else "false",
        "backfilled": "true",
        "output": "Arabic characters (Egyptian script), tashkeel/tatweel stripped at eval",
        **{k: v for k, v in desc.items() if k not in ("model_type", "embedding_type", "is_champion", "group")},
        "mlflow.note.content": build_note_markdown(run_dir.name, desc, n_params),
    }

    train_pts, eval_pts = parse_train_log(run_dir / "train_log.jsonl")
    final_metrics: dict[str, float] = {}
    if train_pts:
        final_metrics["train_loss"] = train_pts[-1][1]
    if info.get("step") is not None:
        final_metrics["total_steps"] = float(info["step"])
    if info.get("epoch") is not None:
        final_metrics["total_epochs"] = float(info["epoch"]) + 1.0  # 0-indexed -> completed passes
    if isinstance(n_params, int):
        final_metrics["n_params"] = float(n_params)
    if info.get("best_cer_pct") is not None:
        final_metrics["best_cer"] = round(float(info["best_cer_pct"]) / 100.0, 6)
    elif eval_pts:
        final_metrics["best_cer"] = round(min(p[1] for p in eval_pts), 6)

    pred_path = run_dir / "dev_preds_beam4.jsonl"
    if pred_path.is_file() and dev_path.is_file():
        final_metrics.update(score_predictions(pred_path, dev_path))

    root_artifacts: list[Path] = []
    for fname in ("run_info.json", "train_log.jsonl", "dev_preds_beam4.jsonl"):
        p = run_dir / fname
        if p.is_file():
            root_artifacts.append(p)

    model_artifacts: list[Path] = []
    for tok_file in sorted(run_dir.glob("*.model")) + sorted(run_dir.glob("*_vocab.json")):
        model_artifacts.append(tok_file)
    if include_model and has_ckpt:
        model_artifacts.append(run_dir / "best.pt")

    return {
        "run_name": run_dir.name,
        "tags": tags,
        "params": params,
        "train_pts": train_pts,
        "eval_pts": eval_pts,
        "final_metrics": final_metrics,
        "root_artifacts": root_artifacts,
        "model_artifacts": model_artifacts,
    }


def _log_model_artifact_safe(client, run_id: str, art: Path, max_mb: float = 95.0) -> None:
    """Upload model artifact, automatically stripping optimizer_state if > max_mb (nginx cap)."""
    if art.suffix != ".pt" or art.stat().st_size <= max_mb * 1e6:
        client.log_artifact(run_id, str(art), artifact_path="model")
        return

    import tempfile
    import torch

    ckpt = torch.load(art, map_location="cpu", weights_only=False)
    slim = {k: ckpt[k] for k in ("model_state", "meta", "step", "epoch", "best_cer") if k in ckpt}
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / art.name
        torch.save(slim, out)
        if out.stat().st_size > max_mb * 1e6 and "model_state" in slim:
            slim["model_state"] = {
                k: (v.half() if v.is_floating_point() else v) for k, v in slim["model_state"].items()
            }
            torch.save(slim, out)
        print(f"  slimmed {art.name}: {art.stat().st_size/1e6:.1f} MB -> {out.stat().st_size/1e6:.1f} MB", flush=True)
        client.log_artifact(run_id, str(out), artifact_path="model")


def upload_payload(payload: dict, client, exp_id: str, existing_run_id: str | None = None) -> None:
    import mlflow
    from mlflow.entities import Metric, Param, RunTag

    now_ms = int(time.time() * 1000)
    if existing_run_id:
        run_id = existing_run_id
        existing = client.get_run(run_id)
        existing_params = set(existing.data.params.keys())
        existing_arts = {a.path for a in client.list_artifacts(run_id)}
        new_params = [Param(k, v) for k, v in payload["params"].items() if k not in existing_params]
        tags = [RunTag(k, v) for k, v in payload["tags"].items()]
        metric_batch: list[Metric] = [Metric(k, v, now_ms, 0) for k, v in payload["final_metrics"].items()]
        # MLflow log_batch limits: 100 params/tags, 1000 metrics per request
        for i in range(0, max(len(new_params), len(tags), len(metric_batch)), 100):
            client.log_batch(
                run_id=run_id,
                params=new_params[i : i + 100],
                tags=tags[i : i + 100],
                metrics=metric_batch[i : i + 100],
            )
        for art in payload["root_artifacts"]:
            if art.name not in existing_arts:
                client.log_artifact(run_id, str(art))
        existing_model_arts = (
            {a.path for a in client.list_artifacts(run_id, "model")} if "model" in existing_arts else set()
        )
        for art in payload["model_artifacts"]:
            if f"model/{art.name}" not in existing_model_arts:
                _log_model_artifact_safe(client, run_id, art)
        return

    with mlflow.start_run(experiment_id=exp_id, run_name=payload["run_name"], tags=payload["tags"]) as run:
        mlflow.log_params(payload["params"])

        metric_batch = []
        for step, loss, lr in payload["train_pts"]:
            metric_batch.append(Metric("train_loss", loss, now_ms, step))
            metric_batch.append(Metric("lr", lr, now_ms, step))
        for step, cer, wer, em in payload["eval_pts"]:
            metric_batch.append(Metric("cer", cer, now_ms, step))
            metric_batch.append(Metric("wer", wer, now_ms, step))
            metric_batch.append(Metric("eval_greedy_EM", em, now_ms, step))

        for i in range(0, len(metric_batch), 900):
            client.log_batch(run_id=run.info.run_id, metrics=metric_batch[i : i + 900])

        if payload["final_metrics"]:
            mlflow.log_metrics(payload["final_metrics"])

        for art in payload["root_artifacts"]:
            mlflow.log_artifact(str(art))
        for art in payload["model_artifacts"]:
            _log_model_artifact_safe(client, run.info.run_id, art)


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    ap = argparse.ArgumentParser(description="Upload finished outputs/*/ runs to MLflow")
    ap.add_argument("run_dirs", nargs="*", default=DEFAULT_RUN_DIRS, help="Run folders under outputs/")
    ap.add_argument("--dev-file", type=Path, default=None, help="Override gold dev_docs.jsonl path")
    ap.add_argument("--no-model", action="store_true", help="Skip uploading best.pt checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="Print what would be uploaded without contacting MLflow")
    ap.add_argument("--replace", action="store_true", help="Delete any existing run with the same name first")
    ap.add_argument("--force", action="store_true", help="Upload even if a run with the same name already exists")
    args = ap.parse_args()

    include_model = not args.no_model
    payloads = [collect_run_payload(Path(d), args.dev_file, include_model) for d in args.run_dirs if Path(d).is_dir()]
    if not payloads:
        sys.exit("No valid run directories found.")

    if args.dry_run:
        for p in payloads:
            root_str = ", ".join(f"{a.name} ({a.stat().st_size/1e6:.2f} MB)" for a in p["root_artifacts"])
            mod_str = ", ".join(f"model/{a.name} ({a.stat().st_size/1e6:.2f} MB)" for a in p["model_artifacts"])
            print(f"\n=== DRY RUN: {p['run_name']} ===")
            print("  Params       :", p["params"])
            print("  Final metrics:", p["final_metrics"])
            print("  Root arts    :", root_str)
            print("  Model arts   :", mod_str)
        return

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        sys.exit("Set MLFLOW_TRACKING_URI (and MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD) first.")

    import mlflow
    from mlflow.tracking import MlflowClient

    exp_name = os.environ.get("MLFLOW_EXPERIMENT", "arabizi")
    exp = mlflow.set_experiment(exp_name)
    if "mlflow.experimentKind" not in exp.tags:
        mlflow.set_experiment_tag("mlflow.experimentKind", "custom_model_development")

    client = MlflowClient()
    existing_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], output_format="list")
    existing_by_name = {r.info.run_name: r.info.run_id for r in existing_runs}

    for p in payloads:
        name = p["run_name"]
        existing_id = existing_by_name.get(name)
        if existing_id and not args.replace and not args.force:
            print(f"skip {name} (already uploaded; use --replace to update in-place or --force for a new run)")
            continue
        t0 = time.time()
        upload_payload(p, client, exp.experiment_id, existing_run_id=existing_id if args.replace else None)
        cer = p["final_metrics"].get("cer", float("nan")) * 100
        mode = "updated" if (existing_id and args.replace) else "uploaded"
        print(f"{mode} {name} | cer={cer:.2f}% | {len(p['root_artifacts'])} root + {len(p['model_artifacts'])} model artifacts ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

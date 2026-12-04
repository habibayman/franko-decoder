"""
Upload finished franko-decoder runs (outputs/*/) to the team MLflow server.

Reads each run folder's metadata (run_info.json or best.pt["meta"]), step-by-step
training/eval curves (train_log.jsonl), and full 3,000-doc beam=4 predictions
(dev_preds_beam4.jsonl), then logs them cleanly to MLflow using batched metric
uploads (fast over HTTPS).

Usage:
  # Preview everything that will be uploaded (no MLflow server needed)
  .venv/bin/python scripts/upload_to_mlflow.py --dry-run

  # Upload the 3 finished Kaggle runs
  export MLFLOW_TRACKING_URI="https://<team-mlflow-domain>"
  export MLFLOW_TRACKING_USERNAME="your-name"
  export MLFLOW_TRACKING_PASSWORD="your-password"
  .venv/bin/python scripts/upload_to_mlflow.py

  # Optionally include best.pt checkpoints (off by default to save VPS disk)
  MLFLOW_LOG_MODEL=1 .venv/bin/python scripts/upload_to_mlflow.py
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
    "outputs/og_transV2_rope_swiglu_8.5M_uni2k_pure",
    "outputs/og_transV1_vanilla_6.8M_uni2k_pure",
    "outputs/og_transV1_vanilla_39.8M_bpe4k_v1",
]


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from local gitignored .env if not already set in os.environ."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_run_metadata(run_dir: Path) -> dict:
    """Load metadata from run_info.json, falling back to best.pt['meta'] if absent."""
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


def score_predictions(pred_path: Path, dev_path: Path) -> dict[str, float | int]:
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
        "dev_doc_CER": round(float(m["cer"]), 6),
        "dev_doc_macro_CER": round(float(m["macro_cer"]), 6),
        "dev_doc_WER": round(float(m["wer"]), 6),
        "dev_doc_EM": round(float(m["exact_match"]), 6),
        "dev_doc_n": int(m["n_docs"]),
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


def collect_run_payload(run_dir: Path, dev_override: Path | None, log_model: bool) -> dict:
    info = load_run_metadata(run_dir)
    split_name, auto_dev = infer_split(run_dir, info)
    dev_path = dev_override or auto_dev
    repr_name = infer_repr(run_dir, info)

    params: dict[str, str] = {
        "model": str(info.get("model", "transformer")),
        "size": str(info.get("size", "unknown")),
        "n_params": str(info.get("n_params", "")),
        "vocab_size": str(info.get("vocab_size", "")),
        "tokenizer": Path(str(info.get("tokenizer", ""))).name,
        "sampling_alpha": str(info.get("sampling_alpha", "")),
        "max_seq_len": str(info.get("max_seq_len", "")),
        "max_steps": str(info.get("max_steps", info.get("step", ""))),
        "lr": str(info.get("lr", "")),
        "split": split_name,
    }
    for k, v in (info.get("model_config") or {}).items():
        if k in ("enc_layers", "dec_layers", "d_model", "n_heads", "d_ff", "pos_enc", "ffn", "norm"):
            params[f"cfg_{k}"] = str(v)
    params = {k: v for k, v in params.items() if v not in ("", "None")}

    tags = {
        "model": str(info.get("model", "transformer")),
        "size": str(info.get("size", "unknown")),
        "repr": repr_name,
        "split": split_name,
        "author": os.environ.get("MLFLOW_TRACKING_USERNAME", "omar"),
        "uploaded_via": "upload_to_mlflow.py",
    }

    train_pts, eval_pts = parse_train_log(run_dir / "train_log.jsonl")
    final_metrics: dict[str, float] = {}
    if info.get("step") is not None:
        final_metrics["final_step"] = float(info["step"])
    if info.get("epoch") is not None:
        final_metrics["final_epoch"] = float(info["epoch"])
    if info.get("best_cer_pct") is not None:
        final_metrics["best_greedy_CER"] = round(float(info["best_cer_pct"]) / 100.0, 6)
    elif eval_pts:
        final_metrics["best_greedy_CER"] = round(min(p[1] for p in eval_pts), 6)

    pred_path = run_dir / "dev_preds_beam4.jsonl"
    if pred_path.is_file() and dev_path.is_file():
        final_metrics.update({k: float(v) for k, v in score_predictions(pred_path, dev_path).items()})

    artifacts: list[Path] = []
    for fname in ("run_info.json", "train_log.jsonl", "dev_preds_beam4.jsonl"):
        p = run_dir / fname
        if p.is_file():
            artifacts.append(p)
    for tok_file in sorted(run_dir.glob("*.model")) + sorted(run_dir.glob("*_vocab.json")):
        artifacts.append(tok_file)
    if log_model and (run_dir / "best.pt").is_file():
        artifacts.append(run_dir / "best.pt")

    return {
        "run_name": run_dir.name,
        "tags": tags,
        "params": params,
        "train_pts": train_pts,
        "eval_pts": eval_pts,
        "final_metrics": final_metrics,
        "artifacts": artifacts,
    }


def upload_payload(payload: dict, client, exp_id: str) -> None:
    import mlflow
    from mlflow.entities import Metric

    now_ms = int(time.time() * 1000)
    with mlflow.start_run(experiment_id=exp_id, run_name=payload["run_name"], tags=payload["tags"]) as run:
        mlflow.log_params(payload["params"])

        metric_batch: list[Metric] = []
        for step, loss, lr in payload["train_pts"]:
            metric_batch.append(Metric("loss", loss, now_ms, step))
            metric_batch.append(Metric("lr", lr, now_ms, step))
        for step, cer, wer, em in payload["eval_pts"]:
            metric_batch.append(Metric("eval_greedy_CER", cer, now_ms, step))
            metric_batch.append(Metric("eval_greedy_WER", wer, now_ms, step))
            metric_batch.append(Metric("eval_greedy_EM", em, now_ms, step))

        # MLflow log_batch accepts up to 1,000 metrics per HTTP request
        for i in range(0, len(metric_batch), 900):
            client.log_batch(run_id=run.info.run_id, metrics=metric_batch[i : i + 900])

        if payload["final_metrics"]:
            mlflow.log_metrics(payload["final_metrics"])

        for art in payload["artifacts"]:
            mlflow.log_artifact(str(art))


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    ap = argparse.ArgumentParser(description="Upload finished outputs/*/ runs to MLflow")
    ap.add_argument("run_dirs", nargs="*", default=DEFAULT_RUN_DIRS, help="Run folders under outputs/")
    ap.add_argument("--dev-file", type=Path, default=None, help="Override gold dev_docs.jsonl path")
    ap.add_argument("--dry-run", action="store_true", help="Print what would be uploaded without contacting MLflow")
    ap.add_argument("--force", action="store_true", help="Upload even if a run with the same name already exists")
    args = ap.parse_args()

    log_model = os.environ.get("MLFLOW_LOG_MODEL") == "1"
    payloads = [collect_run_payload(Path(d), args.dev_file, log_model) for d in args.run_dirs if Path(d).is_dir()]
    if not payloads:
        sys.exit("No valid run directories found.")

    if args.dry_run:
        for p in payloads:
            art_str = ", ".join(f"{a.name} ({a.stat().st_size/1e6:.2f} MB)" for a in p["artifacts"])
            print(f"\n=== DRY RUN: {p['run_name']} ===")
            print("  Tags         :", p["tags"])
            print("  Params       :", p["params"])
            print("  Curves       :", f"{len(p['train_pts'])} train pts, {len(p['eval_pts'])} eval pts")
            print("  Final metrics:", p["final_metrics"])
            print("  Artifacts    :", art_str)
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
    existing = {r.info.run_name for r in mlflow.search_runs(experiment_ids=[exp.experiment_id], output_format="list")}

    for p in payloads:
        if p["run_name"] in existing and not args.force:
            print(f"skip {p['run_name']} (already uploaded; use --force to re-upload)")
            continue
        t0 = time.time()
        upload_payload(p, client, exp.experiment_id)
        cer = p["final_metrics"].get("dev_doc_CER", float("nan")) * 100
        print(f"uploaded {p['run_name']} | dev_doc_CER={cer:.2f}% | {len(p['artifacts'])} artifacts ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

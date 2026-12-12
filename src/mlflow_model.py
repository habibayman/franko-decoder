"""
Self-contained MLflow PyFunc wrapper for franko-decoder models (both Transformer V1 & V2).

Bundled with `code_paths=["src"]` so anyone can run:
    import mlflow.pyfunc
    model = mlflow.pyfunc.load_model("models:/<model_id>")
    preds = model.predict(["ezayak ya sa7by", "ana 3ayez aroo7 el gam3a bokra"], params={"beam": 4})
"""
from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import torch
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema

from src.dataset import pad_batch
from src.models import build_model
from src.preprocessing import rejoin_doc_from_chunks, split_doc_into_chunks
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, load_tokenizer


def get_model_signature(default_beam: int = 4) -> ModelSignature:
    return ModelSignature(
        inputs=Schema([ColSpec("string")]),
        outputs=Schema([ColSpec("string")]),
        params=ParamSchema([ParamSpec("beam", "long", default_beam)]),
    )


def _extract_texts(model_input: Any) -> list[str]:
    if isinstance(model_input, str):
        return [model_input]
    if isinstance(model_input, list):
        return [str(x) for x in model_input]
    # Handle pandas DataFrame / Series or numpy arrays without requiring pandas import
    if hasattr(model_input, "iloc"):
        if hasattr(model_input, "columns"):
            col = model_input.columns[0]
            return [str(x) for x in model_input[col].tolist()]
        return [str(x) for x in model_input.tolist()]
    if hasattr(model_input, "tolist"):
        vals = model_input.tolist()
        if isinstance(vals, list) and vals and isinstance(vals[0], list):
            return [str(row[0]) for row in vals]
        return [str(x) for x in vals]
    return [str(x) for x in model_input]


class FrankoPyfuncModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(context.artifacts["checkpoint"], map_location=self.device, weights_only=False)
        meta = ckpt["meta"]
        self.max_seq_len = int(meta.get("max_seq_len", 384))
        self.default_chunk_chars = 400 if self.max_seq_len >= 512 else 250
        self.tokenizer = load_tokenizer(context.artifacts["tokenizer"])
        self.model = build_model(
            meta["model"],
            meta["size"],
            vocab_size=int(meta["vocab_size"]),
            pad_id=PAD_ID,
        ).to(self.device)
        state = ckpt["model_state"]
        # Ensure float32 weights on CPU if checkpoint was saved in fp16
        if self.device.type == "cpu":
            state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: Any,
        params: dict[str, Any] | None = None,
    ) -> list[str]:
        texts = _extract_texts(model_input)
        beam = int((params or {}).get("beam", 4))
        max_chunk_chars = int((params or {}).get("max_chunk_chars", self.default_chunk_chars))
        batch_lines = int((params or {}).get("batch_lines", 32))

        all_chunks: list[str] = []
        doc_layouts = []
        for doc in texts:
            chunks, layout = split_doc_into_chunks(doc, max_chunk_chars=max_chunk_chars)
            start = len(all_chunks)
            all_chunks.extend(chunks)
            doc_layouts.append((start, len(all_chunks), layout))

        if not all_chunks:
            return ["" for _ in texts]

        encoded = [
            self.tokenizer.encode(ch, add_bos=False, add_eos=True)[: self.max_seq_len]
            for ch in all_chunks
        ]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        decoded_chunks = [""] * len(all_chunks)
        use_amp = self.device.type == "cuda"

        for pos in range(0, len(order), batch_lines):
            idx_chunk = order[pos : pos + batch_lines]
            src_ids = pad_batch([encoded[i] for i in idx_chunk], PAD_ID).to(self.device)
            max_new = min(self.max_seq_len, int(src_ids.size(1) * 1.4) + 16)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if beam > 1:
                    pred_ids = self.model.beam_decode(
                        src_ids,
                        bos_id=BOS_ID,
                        eos_id=EOS_ID,
                        beam_size=beam,
                        max_new_tokens=max_new,
                        length_penalty=0.6,
                    )
                else:
                    pred_ids = self.model.greedy_decode(
                        src_ids, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=max_new
                    )
            for orig_i, ids in zip(idx_chunk, pred_ids):
                decoded_chunks[orig_i] = self.tokenizer.decode(ids)

        return [
            rejoin_doc_from_chunks(decoded_chunks[start:end], layout)
            for start, end, layout in doc_layouts
        ]

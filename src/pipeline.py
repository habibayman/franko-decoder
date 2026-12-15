import gc
import pickle
import numpy as np
import torch

from features import build_features
from lm import load_lm
from mbr import mbr_select
from models import load_checkpoint
from preprocess import normalize_input, chunk_line
from scoring import translate, seq2seq_scores, ctc_scores


def _free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class PureMBREnsemble:
    """Final 4-model bidirectional Pure MBR ensemble (e.g. 78M+46M L2R beam-5 & R2L greedy) + length guard.

    With low_vram=True (default), loads one checkpoint onto GPU at a time so 78M+46M bidirectional
    ensembles run cleanly on 8 GB GPUs as well as A100/L4.
    """

    def __init__(
        self,
        l2r_paths,
        r2l_paths,
        beam=5,
        arabic_only=True,
        length_guard=True,
        max_tokens=32000,
        use_bf16=False,
        low_vram=True,
        device=None,
    ):
        if not l2r_paths:
            raise ValueError("Provide at least one --l2r checkpoint")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.l2r_paths = list(l2r_paths)
        self.r2l_paths = list(r2l_paths)
        self.beam = beam
        self.arabic_only = arabic_only
        self.length_guard = length_guard
        self.max_tokens = max_tokens
        self.use_bf16 = use_bf16
        self.low_vram = low_vram
        self._loaded = None

        if not self.low_vram:
            self._loaded = {p: load_checkpoint(p, self.device)[:3] for p in self.l2r_paths + self.r2l_paths}
            for p in self.r2l_paths:
                if not getattr(self._loaded[p][0], "reverse_tgt", False):
                    raise ValueError(f"Expected a reverse-target checkpoint for r2l: {p}")

    def _with_model(self, path, fn, expect_r2l=False):
        if self._loaded is not None:
            return fn(self._loaded[path])
        pack = load_checkpoint(path, self.device)[:3]
        if expect_r2l and not getattr(pack[0], "reverse_tgt", False):
            _free_gpu(pack)
            raise ValueError(f"Expected a reverse-target checkpoint for r2l: {path}")
        try:
            return fn(pack)
        finally:
            _free_gpu(pack)

    def translate_lines(self, lines):
        if not lines:
            return []
        pairs = [(s, "") for s in lines]

        # 1. Generate candidates: L2R models use beam-k n-best, R2L models use greedy
        l2r_cands = [
            self._with_model(
                p,
                lambda pk: [
                    [t for _, t in hyps]
                    for hyps in translate(
                        *pk, pairs, self.device, beam=self.beam, nbest=self.beam,
                        max_tokens=self.max_tokens, arabic_only=self.arabic_only, use_bf16=self.use_bf16,
                    )
                ],
            )
            for p in self.l2r_paths
        ]
        r2l_cands = [
            self._with_model(
                p,
                lambda pk: translate(
                    *pk, pairs, self.device, beam=1,
                    max_tokens=self.max_tokens, arabic_only=self.arabic_only, use_bf16=self.use_bf16,
                ),
                expect_r2l=True,
            )
            for p in self.r2l_paths
        ]

        # 2. Build deduplicated candidate pool per chunk
        pools, flat_s, flat_h, flat_idx = [], [], [], []
        for ri in range(len(lines)):
            seen, cs = set(), []
            for mc in l2r_cands:
                for t in mc[ri]:
                    if t not in seen:
                        seen.add(t)
                        cs.append(t)
            for mc in r2l_cands:
                t = mc[ri]
                if t not in seen:
                    seen.add(t)
                    cs.append(t)
            pools.append(cs)
            for ci, t in enumerate(cs):
                flat_s.append(lines[ri])
                flat_h.append(t)
                flat_idx.append((ri, ci))

        # 3. Cross-score every candidate with every model in the ensemble
        all_paths = [(p, False) for p in self.l2r_paths] + [(p, True) for p in self.r2l_paths]
        per_model_scores = []
        for path, is_r2l in all_paths:
            vals = self._with_model(
                path,
                lambda pk: seq2seq_scores(
                    *pk, flat_s, flat_h, self.device, max_tokens=self.max_tokens, use_bf16=self.use_bf16
                ),
                expect_r2l=is_r2l,
            )
            mat = [[0.0] * len(cs) for cs in pools]
            for (ri, ci), v in zip(flat_idx, vals):
                mat[ri][ci] = float(v)
            per_model_scores.append(mat)

        # 4. Closed-form equal-weight Levenshtein MBR + deterministic length guard
        out, self.guard_fired = [], 0
        for ri, cs in enumerate(pools):
            pick, fired = mbr_select(
                lines[ri],
                cs,
                [m[ri] for m in per_model_scores],
                length_guard=self.length_guard,
            )
            if fired:
                self.guard_fired += 1
            out.append(pick)
        return out

    def __call__(self, docs, max_len=340):
        pieces, layout = [], []
        for doc in docs:
            doc_layout = []
            for line in doc.split("\n"):
                norm = normalize_input(line)
                if not norm:
                    doc_layout.append(None)
                    continue
                idx = []
                for ch in chunk_line(norm, max_len):
                    idx.append(len(pieces))
                    pieces.append(ch)
                doc_layout.append(idx)
            layout.append(doc_layout)
        preds = self.translate_lines(pieces)
        return [
            "\n".join(
                "" if idx is None else " ".join(preds[i].strip() for i in idx if preds[i].strip())
                for idx in dl
            )
            for dl in layout
        ]


class BidirEnsemble:
    def __init__(self, l2r_path, r2l_path, ctc_path, lm_path, reranker_path,
                 beam=5, arabic_only=True, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.beam = beam
        self.arabic_only = arabic_only

        self.l2r = load_checkpoint(l2r_path, self.device)[:3]
        self.r2l = load_checkpoint(r2l_path, self.device)[:3]
        if not getattr(self.r2l[0], "reverse_tgt", False):
            raise ValueError(f"Expected a reverse-target checkpoint for r2l: {r2l_path}")
        self.ctc = load_checkpoint(ctc_path, self.device)[:3]
        self.lm = load_lm(lm_path)

        with open(reranker_path, "rb") as f:
            bundle = pickle.load(f)
        self.reranker = bundle["model"] if isinstance(bundle, dict) else bundle

    def score_candidates(self, pairs):
        # generate candidates from l2r beam-5, r2l greedy, and ctc greedy
        srcs = [s for s, _ in pairs]
        l2r_nb = translate(*self.l2r, pairs, self.device, beam=self.beam, nbest=self.beam,
                           max_tokens=36000, arabic_only=self.arabic_only)
        r2l_hyp = translate(*self.r2l, pairs, self.device, beam=1,
                            max_tokens=36000, arabic_only=self.arabic_only)
        ctc_hyp = translate(*self.ctc, pairs, self.device, beam=1,
                            max_tokens=16000, arabic_only=self.arabic_only)

        rows, need_l2r, need_r2l = [], [], []
        for ri, (src, nb, rh, ch) in enumerate(zip(srcs, l2r_nb, r2l_hyp, ctc_hyp)):
            idx_map, cands, l2r_sc, r2l_sc = {}, [], [], []
            l2r_rank, is_r2l, is_ctc = [], [], []

            def add(txt):
                if txt in idx_map:
                    return idx_map[txt]
                ci = len(cands)
                idx_map[txt] = ci
                cands.append(txt)
                l2r_sc.append(None)
                r2l_sc.append(None)
                l2r_rank.append(-1)
                is_r2l.append(False)
                is_ctc.append(False)
                return ci

            for rk, (sc, txt) in enumerate(nb):
                ci = add(txt)
                if l2r_rank[ci] == -1:
                    l2r_rank[ci] = rk
                if l2r_sc[ci] is None:
                    l2r_sc[ci] = sc
            is_r2l[add(rh)] = True
            is_ctc[add(ch)] = True

            # only teacher-force candidates that do not already have a beam score
            for ci, txt in enumerate(cands):
                if l2r_sc[ci] is None:
                    need_l2r.append((ri, ci, src, txt))
                if r2l_sc[ci] is None:
                    need_r2l.append((ri, ci, src, txt))

            rows.append({
                "src": src,
                "cands": cands,
                "l2r": l2r_sc,
                "r2l": r2l_sc,
                "ctc": [0.0] * len(cands),
                "lm": [self.lm.logprob(t) for t in cands],
                "l2r_rank": l2r_rank,
                "is_r2l": is_r2l,
                "is_ctc": is_ctc,
            })

        if need_l2r:
            vals = seq2seq_scores(*self.l2r, [x[2] for x in need_l2r], [x[3] for x in need_l2r], self.device)
            for (ri, ci, _, _), v in zip(need_l2r, vals):
                rows[ri]["l2r"][ci] = v
        if need_r2l:
            vals = seq2seq_scores(*self.r2l, [x[2] for x in need_r2l], [x[3] for x in need_r2l], self.device)
            for (ri, ci, _, _), v in zip(need_r2l, vals):
                rows[ri]["r2l"][ci] = v
        c_all = ctc_scores(*self.ctc, srcs, [r["cands"] for r in rows], self.device)
        for r, cs in zip(rows, c_all):
            r["ctc"] = cs
        return rows

    def translate_lines(self, lines):
        # pick the candidate with the lowest predicted extra character error
        if not lines:
            return []
        rows = self.score_candidates([(s, "") for s in lines])
        feats = [build_features(r) for r in rows]
        preds = self.reranker.predict(np.vstack(feats))
        out, pos = [], 0
        for r, f in zip(rows, feats):
            n = len(f)
            out.append(r["cands"][int(np.argmin(preds[pos:pos + n]))])
            pos += n
        return out

    def __call__(self, docs, max_len=384):
        # preserve blank lines and chunk overlong lines, then rejoin after decoding
        pieces, layout = [], []
        for doc in docs:
            doc_layout = []
            for line in doc.split("\n"):
                norm = normalize_input(line)
                if not norm:
                    doc_layout.append(None)
                    continue
                idx = []
                for ch in chunk_line(norm, max_len):
                    idx.append(len(pieces))
                    pieces.append(ch)
                doc_layout.append(idx)
            layout.append(doc_layout)
        preds = self.translate_lines(pieces)
        return [
            "\n".join("" if idx is None else " ".join(preds[i] for i in idx) for idx in dl)
            for dl in layout
        ]

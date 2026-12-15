import numpy as np
from rapidfuzz.distance import Levenshtein


def _max_run(text):
    best = cur = 0
    prev = None
    for ch in text:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        if cur > best:
            best = cur
    return best


def _softmax(vals):
    x = vals - np.max(vals)
    e = np.exp(np.clip(x, -40.0, 0.0))
    return e / (e.sum() + 1e-12)


def _margin(vals):
    if len(vals) < 2:
        return 0.0
    s = np.sort(vals)
    return float(s[-1] - s[-2])


def build_features(row, idx=None):
    # build within-line relative features so scores compare cleanly across lines
    if idx is None:
        idx = list(range(len(row["cands"])))
    cands = [row["cands"][j] for j in idx]
    src = row["src"]
    lsrc = max(1, len(src))
    src_run = _max_run(src)

    z = np.array([row["l2r"][j] for j in idx], dtype=float)
    rv = np.array([row["r2l"][j] for j in idx], dtype=float)
    l = np.array([row["lm"][j] for j in idx], dtype=float)
    c = np.array([row["ctc"][j] for j in idx], dtype=float)
    lens = np.array([len(t) for t in cands], dtype=float)

    # unnormalized sequence log-probs alongside per-char averages
    z_s = z * (lens + 1.0)
    r_s = rv * (lens + 1.0)
    c_s = c * (lens + 1.0)
    tot = 2.0 * z + 2.0 * rv + 0.3 * c + 0.05 * l
    tot_s = 2.0 * z_s + 2.0 * r_s + 0.3 * c_s

    # gaps relative to the top-scoring candidate on this line
    gz, gr, gl, gc = z - z.max(), rv - rv.max(), l - l.max(), c - c.max()
    gz_s, gr_s, gc_s = z_s - z_s.max(), r_s - r_s.max(), c_s - c_s.max()
    gtot, gtot_s = tot - tot.max(), tot_s - tot_s.max()

    # candidate posteriors and top-1 vs top-2 margins
    pz, pr, pc = _softmax(z_s), _softmax(r_s), _softmax(c_s)
    p_blend = _softmax(0.45 * z_s + 0.45 * r_s + 0.10 * c_s)
    mz, mr, mc = _margin(z_s), _margin(r_s), _margin(c_s)

    # pairwise edit distances and posterior-weighted consensus (mbr)
    dist = np.array([[Levenshtein.distance(x, y) for y in cands] for x in cands], dtype=float)
    i_z = int(np.argmax(z))
    i_r = int(np.argmax(rv))
    i_c = int(np.argmax(c))
    i_tot = int(np.argmax(tot))
    mbr_b = dist @ p_blend
    mbr_bg = mbr_b - mbr_b.min()
    mbr_z = dist @ pz
    mbr_r = dist @ pr

    # surface checks for repetition loops and extra tanween
    tanween = np.array([t.count("ً") + t.count("ٍ") + t.count("ٌ") for t in cands], dtype=float)
    tanween_g = tanween - tanween.min()
    runs = np.array([_max_run(t) for t in cands], dtype=float)
    spaces = np.array([t.count(" ") for t in cands], dtype=float)

    feats = []
    for k, j in enumerate(idx):
        zr = float(row["l2r_rank"][j]) if row["l2r_rank"][j] >= 0 else np.nan
        is_rg = int(row["is_r2l"][j])
        is_c = int(row["is_ctc"][j])
        n_gen = float((row["l2r_rank"][j] >= 0) + is_rg + is_c)
        n_top1 = float((row["l2r_rank"][j] == 0) + is_rg + is_c)
        feats.append([
            gz[k], gr[k], gl[k], gtot[k], 0.5 * (gz[k] + gr[k]),
            gz_s[k], gr_s[k], gtot_s[k], 0.5 * (gz_s[k] + gr_s[k]),
            pz[k], pr[k], p_blend[k], mz, mr,
            gz[k] - gr[k], gz_s[k] - gr_s[k],
            zr, float(is_rg), n_gen, n_top1,
            float(k == i_z), float(k == i_r),
            dist[k, i_z], dist[k, i_r], dist[k, i_tot],
            mbr_bg[k], mbr_z[k], mbr_r[k],
            lens[k] / lsrc, lens[k] - lens[i_tot], runs[k] - src_run,
            tanween_g[k], spaces[k] - spaces[i_tot], float(k == i_tot),
            gc[k], gc_s[k], pc[k], mc, gz[k] - gc[k], gr[k] - gc[k],
            float(is_c), float(k == i_c), dist[k, i_c],
        ])
    return np.array(feats, dtype=np.float32)

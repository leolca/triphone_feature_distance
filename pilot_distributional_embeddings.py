#!/usr/bin/env python3
"""Pilot: Distributional (PPMI+SVD) vs. Articulatory (PanPhon) Geometry across 17 languages."""

import os
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)


def build_ppmi_embeddings(word_seg_counts, vocab, window=1, dim=12):
    """Build deterministic PPMI + SVD segment embeddings from token-weighted words."""
    # Context vocabulary includes boundary markers #_L and #_R + positional offsets
    v_idx = {s: i for i, s in enumerate(vocab)}
    n_v = len(vocab)

    # Positional context tokens: (offset, seg)
    ctx_counts = Counter()
    pair_counts = Counter()
    row_counts = np.zeros(n_v, dtype=np.float64)

    for segs, count in word_seg_counts:
        padded = ["#"] + segs + ["#"]
        L = len(padded)
        for pos in range(1, L - 1):
            w = padded[pos]
            if w not in v_idx:
                continue
            wi = v_idx[w]
            row_counts[wi] += count
            for off in range(-window, window + 1):
                if off == 0:
                    continue
                c_pos = pos + off
                if 0 <= c_pos < L:
                    ctx = (off, padded[c_pos])
                    ctx_counts[ctx] += count
                    pair_counts[(wi, ctx)] += count

    ctxs = list(ctx_counts.keys())
    c_idx = {c: j for j, c in enumerate(ctxs)}
    n_c = len(ctxs)

    M = np.zeros((n_v, n_c), dtype=np.float64)
    for (wi, ctx), cnt in pair_counts.items():
        M[wi, c_idx[ctx]] = cnt

    total = M.sum()
    if total == 0:
        return None
    row_sum = M.sum(axis=1, keepdims=True)
    col_sum = M.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((M * total) / (row_sum * col_sum))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = np.maximum(pmi, 0.0)

    k = min(dim, min(n_v, n_c) - 1)
    if k < 2:
        return None
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    emb = U[:, :k] * np.sqrt(S[:k])
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms


def rsa_correlation(segs, emb, fdc: FeatureDistanceCache):
    """Spearman correlation between distributional cosine distance and PanPhon Hamming distance."""
    n = len(segs)
    if n < 5:
        return np.nan, 0
    tri_idx = np.triu_indices(n, k=1)
    cos_sim = emb @ emb.T
    d_dist = (1.0 - cos_sim)[tri_idx]

    vecs = np.array([fdc.seg_to_vec(s) for s in segs], dtype=np.int8)
    # Pairwise Hamming distance
    d_art = np.sum(vecs[:, None, :] != vecs[None, :, :], axis=2)[tri_idx]
    rho, _ = stats.spearmanr(d_dist, d_art)
    return float(rho), n


def main():
    fdc = FeatureDistanceCache()
    rng = np.random.default_rng(42)
    rows = []

    for code, name, family, mode in LANGUAGES:
        path = os.path.join("data", "ud", f"{code}.conllu")
        if not os.path.exists(path):
            continue
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)

        word_seg_counts = []
        seg_freq = Counter()
        for word, count in word_counts.items():
            segs = transcribe(word)
            if not segs:
                continue
            word_seg_counts.append((segs, count))
            for s in segs:
                seg_freq[s] += count

        # Keep segments with >= 30 tokens so SVD isn't dominated by hapax noise
        vocab = [s for s, c in seg_freq.most_common() if c >= 30]
        if len(vocab) < 10:
            vocab = [s for s, _ in seg_freq.most_common()]

        emb_real = build_ppmi_embeddings(word_seg_counts, vocab, window=1, dim=12)

        # C/V-template-preserving within-word shuffle (1 seed for quick pilot)
        shuf_words = []
        for segs, count in word_seg_counts:
            syls = [1 if fdc.seg_to_vec(s)[0] == 1 else 0 for s in segs]  # index 0 is syl
            c_pool = [s for s, sy in zip(segs, syls) if sy == 0]
            v_pool = [s for s, sy in zip(segs, syls) if sy == 1]
            if len(c_pool) > 1:
                rng.shuffle(c_pool)
            if len(v_pool) > 1:
                rng.shuffle(v_pool)
            ci = vi = 0
            new_segs = []
            for sy in syls:
                if sy == 1:
                    new_segs.append(v_pool[vi])
                    vi += 1
                else:
                    new_segs.append(c_pool[ci])
                    ci += 1
            shuf_words.append((new_segs, count))
        emb_cv = build_ppmi_embeddings(shuf_words, vocab, window=1, dim=12)

        # Partition vocab into C (syl != 1) and V (syl == 1)
        c_idx = [i for i, s in enumerate(vocab) if fdc.seg_to_vec(s)[0] != 1]
        v_idx = [i for i, s in enumerate(vocab) if fdc.seg_to_vec(s)[0] == 1]
        c_segs = [vocab[i] for i in c_idx]
        v_segs = [vocab[i] for i in v_idx]

        rho_all_real, n_all = rsa_correlation(vocab, emb_real, fdc)
        rho_c_real, n_c = rsa_correlation(c_segs, emb_real[c_idx], fdc)
        rho_v_real, n_v = rsa_correlation(v_segs, emb_real[v_idx], fdc)

        rho_all_cv, _ = rsa_correlation(vocab, emb_cv, fdc)
        rho_c_cv, _ = rsa_correlation(c_segs, emb_cv[c_idx], fdc)
        rho_v_cv, _ = rsa_correlation(v_segs, emb_cv[v_idx], fdc)

        rows.append({
            "code": code,
            "language": name,
            "n_vocab": n_all,
            "n_C": n_c,
            "n_V": n_v,
            "rho_all_real": round(rho_all_real, 3),
            "rho_all_cv": round(rho_all_cv, 3),
            "rho_C_real": round(rho_c_real, 3),
            "rho_C_cv": round(rho_c_cv, 3),
            "rho_V_real": round(rho_v_real, 3),
            "rho_V_cv": round(rho_v_cv, 3),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nSummary (Wilcoxon real vs C/V-shuffled):")
    for col_r, col_c, label in [
        ("rho_all_real", "rho_all_cv", "All segments"),
        ("rho_C_real", "rho_C_cv", "Consonants only"),
        ("rho_V_real", "rho_V_cv", "Vowels only"),
    ]:
        sub = df[[col_r, col_c]].dropna()
        w, p = stats.wilcoxon(sub[col_r], sub[col_c], alternative="greater")
        print(f"  {label:16s}: mean real={sub[col_r].mean():.3f}, mean cv={sub[col_c].mean():.3f}, W={w:.1f}, p={p:.2e} ({(sub[col_r] > sub[col_c]).sum()}/{len(sub)} higher)")


if __name__ == "__main__":
    main()

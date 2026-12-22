#!/usr/bin/env python3
"""Compare Hamming, standardized Euclidean, and regularized Mahalanobis feature distances
against distributional (PPMI+SVD) segment embeddings across 17 languages."""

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
from pilot_distributional_embeddings import build_ppmi_embeddings


def pairwise_dists(vecs: np.ndarray, metric: str, reg: float = 0.5):
    n = vecs.shape[0]
    tri = np.triu_indices(n, k=1)
    diff = vecs[:, None, :] - vecs[None, :, :]  # (n, n, 24)

    if metric == "hamming":
        dmat = np.sum(vecs[:, None, :] != vecs[None, :, :], axis=2).astype(np.float64)
    elif metric == "std_euclid":
        var = np.var(vecs.astype(np.float64), axis=0)
        inv_var = 1.0 / (var + reg)
        dmat = np.sqrt(np.sum((diff ** 2) * inv_var[None, None, :], axis=2))
    elif metric == "mahalanobis":
        X = vecs.astype(np.float64)
        cov = np.cov(X, rowvar=False)
        cov_reg = cov + reg * np.eye(X.shape[1])
        inv_cov = np.linalg.inv(cov_reg)
        # Mahalanobis: sqrt(d^T inv_cov d)
        sq = np.einsum("ijk,kl,ijl->ij", diff, inv_cov, diff)
        dmat = np.sqrt(np.maximum(sq, 0.0))
    else:
        raise ValueError(metric)
    return dmat[tri]


def main():
    fdc = FeatureDistanceCache()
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

        vocab = [s for s, c in seg_freq.most_common() if c >= 30]
        if len(vocab) < 10:
            vocab = [s for s, _ in seg_freq.most_common()]

        emb = build_ppmi_embeddings(word_seg_counts, vocab, window=1, dim=12)
        c_idx = [i for i, s in enumerate(vocab) if fdc.seg_to_vec(s)[0] != 1]

        # All segments
        tri_all = np.triu_indices(len(vocab), k=1)
        d_dist_all = (1.0 - (emb @ emb.T))[tri_all]
        vecs_all = np.array([fdc.seg_to_vec(s) for s in vocab], dtype=np.int8)

        # Consonants only
        emb_c = emb[c_idx]
        tri_c = np.triu_indices(len(c_idx), k=1)
        d_dist_c = (1.0 - (emb_c @ emb_c.T))[tri_c]
        vecs_c = vecs_all[c_idx]

        row = {"code": code, "language": name}
        for scope, d_dist, vecs in [("all", d_dist_all, vecs_all), ("C", d_dist_c, vecs_c)]:
            for m in ["hamming", "std_euclid", "mahalanobis"]:
                d_art = pairwise_dists(vecs, m, reg=0.5)
                rho, _ = stats.spearmanr(d_dist, d_art)
                row[f"{scope}_{m}"] = round(float(rho), 3)
        rows.append(row)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nMean Spearman rho across 17 languages:")
    for scope in ["all", "C"]:
        print(f"  [{scope}] Hamming={df[f'{scope}_hamming'].mean():.3f}, "
              f"StdEuclid={df[f'{scope}_std_euclid'].mean():.3f}, "
              f"Mahalanobis={df[f'{scope}_mahalanobis'].mean():.3f}")
    w, p = stats.wilcoxon(df["C_mahalanobis"], df["C_hamming"])
    print(f"\nWilcoxon (C_mahalanobis vs C_hamming): W={w:.1f}, p={p:.3e} "
          f"({(df['C_mahalanobis'] > df['C_hamming']).sum()}/17 higher)")


if __name__ == "__main__":
    main()

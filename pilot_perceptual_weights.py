#!/usr/bin/env python3
"""Pilot: Learn perceptually weighted PanPhon feature metric from Miller & Nicely (1955)
and test cross-linguistic transfer to distributional embeddings + falsifiability vs. random weights."""

import os
from collections import Counter
import numpy as np
import pandas as pd
from scipy import optimize, stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_distributional_embeddings import build_ppmi_embeddings

MN_TO_IPA = {
    "PA": "p", "TA": "t", "KA": "k", "FA": "f",
    "THETA": "θ", "SA": "s", "SHA": "ʃ", "BA": "b",
    "DA": "d", "GA": "ɡ", "VA": "v", "THAT": "ð",
    "ZA": "z", "ZHA": "ʒ", "MA": "m", "NA": "n",
}


def fit_perceptual_weights(fdc: FeatureDistanceCache):
    df_mn = pd.read_csv("data/miller_nicely_1955.csv", index_col=0, keep_default_na=False)
    labels = list(df_mn.index)
    ipas = [MN_TO_IPA[lbl] for lbl in labels]
    vecs = np.array([fdc.seg_to_vec(p) for p in ipas], dtype=np.float64)
    feat_names = fdc.ft.names

    n = len(ipas)
    tri = np.triu_indices(n, k=1)
    sim = df_mn.values[tri]
    # Shepard's universal law: perceptual distance ~ -log(similarity + eps)
    d_perc = -np.log(sim + 0.005)
    # Center/scale for readability
    d_perc = (d_perc - d_perc.min()) / (d_perc.max() - d_perc.min())

    # Feature-difference matrix X: (120, 24)
    X = np.abs(vecs[:, None, :] - vecs[None, :, :])[tri]

    # Unweighted Hamming correlation with perceptual distance
    d_ham = X.sum(axis=1)
    rho_ham, _ = stats.spearmanr(d_ham, d_perc)
    r_ham, _ = stats.pearsonr(d_ham, d_perc)

    # Fit non-negative weights with slight L2 regularization (ridge NNLS)
    lam = 0.5
    X_aug = np.vstack([X, np.sqrt(lam) * np.eye(X.shape[1])])
    y_aug = np.concatenate([d_perc, np.zeros(X.shape[1])])
    w, _ = optimize.nnls(X_aug, y_aug)
    if w.sum() > 0:
        w = w / w.mean()  # normalize so average weight = 1.0

    d_weighted = X @ w
    rho_w, _ = stats.spearmanr(d_weighted, d_perc)
    r_w, _ = stats.pearsonr(d_weighted, d_perc)

    print("=== Miller & Nicely (1955) Perceptual Fit (120 consonant pairs) ===")
    print(f"  Unweighted Hamming : Spearman rho = {rho_ham:.3f}, Pearson r = {r_ham:.3f}")
    print(f"  Weighted Features  : Spearman rho = {rho_w:.3f}, Pearson r = {r_w:.3f}")
    print("\nTop learned PanPhon feature weights (normalized mean = 1.0):")
    order = np.argsort(w)[::-1]
    for idx in order:
        if w[idx] > 0.05:
            print(f"  {feat_names[idx]:8s}: {w[idx]:.3f}")
    return w, feat_names


def main():
    fdc = FeatureDistanceCache()
    w, _ = fit_perceptual_weights(fdc)
    rng = np.random.default_rng(42)

    # 200 random permutations of w for Takahashi falsifiability check
    w_perms = np.array([rng.permutation(w) for _ in range(200)])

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

        emb_c = emb[c_idx]
        tri_c = np.triu_indices(len(c_idx), k=1)
        d_dist_c = (1.0 - (emb_c @ emb_c.T))[tri_c]

        vecs_c = np.array([fdc.seg_to_vec(vocab[i]) for i in c_idx], dtype=np.float64)
        X_c = np.abs(vecs_c[:, None, :] - vecs_c[None, :, :])[tri_c]

        rho_ham, _ = stats.spearmanr(X_c.sum(axis=1), d_dist_c)
        rho_w, _ = stats.spearmanr(X_c @ w, d_dist_c)

        # Random weight permutation baseline
        perm_rhos = [stats.spearmanr(X_c @ wp, d_dist_c)[0] for wp in w_perms]
        perm_mean = float(np.mean(perm_rhos))

        rows.append({
            "code": code,
            "language": name,
            "C_hamming": round(float(rho_ham), 3),
            "C_percept_w": round(float(rho_w), 3),
            "C_rand_w": round(perm_mean, 3),
        })

    df = pd.DataFrame(rows)
    print("\n=== Cross-linguistic Transfer: Consonant Embeddings vs Feature Metrics ===")
    print(df.to_string(index=False))
    print(f"\nMean rho: Hamming={df['C_hamming'].mean():.3f}, "
          f"PerceptWeighted={df['C_percept_w'].mean():.3f}, "
          f"RandPermWeights={df['C_rand_w'].mean():.3f}")
    w1, p1 = stats.wilcoxon(df["C_percept_w"], df["C_hamming"], alternative="greater")
    w2, p2 = stats.wilcoxon(df["C_percept_w"], df["C_rand_w"], alternative="greater")
    print(f"Wilcoxon PerceptWeighted > Hamming    : W={w1:.1f}, p={p1:.3e} ({(df['C_percept_w'] > df['C_hamming']).sum()}/17)")
    print(f"Wilcoxon PerceptWeighted > RandPermW  : W={w2:.1f}, p={p2:.3e} ({(df['C_percept_w'] > df['C_rand_w']).sum()}/17)")


if __name__ == "__main__":
    main()

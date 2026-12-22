#!/usr/bin/env python3
"""Feature-by-feature leave-one-segment-out linear decoding from 12-D PPMI+SVD embeddings
across 17 languages (Real vs. C/V-shuffled baseline)."""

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


def loo_ridge_corr(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> float:
    """Leave-one-out ridge regression Pearson r (fast closed-form)."""
    n = X.shape[0]
    if n < 8 or len(np.unique(y)) < 2:
        return np.nan
    # Minority class count >= 3
    vals, cnts = np.unique(y, return_counts=True)
    if cnts.min() < 3:
        return np.nan
    preds = np.empty(n, dtype=np.float64)
    I = np.eye(X.shape[1] + 1)
    I[-1, -1] = 0.0  # don't regularize intercept
    X_b = np.hstack([X, np.ones((n, 1))])
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xt = X_b[mask]
        yt = y[mask]
        w = np.linalg.solve(Xt.T @ Xt + alpha * I, Xt.T @ yt)
        preds[i] = X_b[i] @ w
    if np.std(preds) == 0:
        return 0.0
    r, _ = stats.pearsonr(preds, y)
    return float(r)


def main():
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    rng = np.random.default_rng(42)

    all_records = []
    c_records = []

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

        emb_real = build_ppmi_embeddings(word_seg_counts, vocab, window=1, dim=12)

        # C/V-shuffled control
        shuf_words = []
        for segs, count in word_seg_counts:
            syls = [1 if fdc.seg_to_vec(s)[0] == 1 else 0 for s in segs]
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
                    new_segs.append(v_pool[vi]); vi += 1
                else:
                    new_segs.append(c_pool[ci]); ci += 1
            shuf_words.append((new_segs, count))
        emb_cv = build_ppmi_embeddings(shuf_words, vocab, window=1, dim=12)

        vecs = np.array([fdc.seg_to_vec(s) for s in vocab], dtype=np.float64)
        c_idx = [i for i, s in enumerate(vocab) if vecs[i, 0] != 1]

        for k, fname in enumerate(feat_names):
            r_all = loo_ridge_corr(emb_real, vecs[:, k])
            r_all_cv = loo_ridge_corr(emb_cv, vecs[:, k])
            if not np.isnan(r_all):
                all_records.append({"lang": code, "feature": fname, "real": r_all, "cv": r_all_cv})

            r_c = loo_ridge_corr(emb_real[c_idx], vecs[c_idx, k])
            r_c_cv = loo_ridge_corr(emb_cv[c_idx], vecs[c_idx, k])
            if not np.isnan(r_c):
                c_records.append({"lang": code, "feature": fname, "real": r_c, "cv": r_c_cv})

    df_all = pd.DataFrame(all_records)
    df_c = pd.DataFrame(c_records)

    print("=== Feature Decoding (All Segments: LOO Ridge Pearson r) ===")
    agg_all = df_all.groupby("feature").agg(
        n_langs=("real", "count"),
        mean_real=("real", "mean"),
        mean_cv=("cv", "mean"),
    ).reset_index()
    agg_all["diff"] = agg_all["mean_real"] - agg_all["mean_cv"]
    print(agg_all.sort_values("mean_real", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Feature Decoding (Consonants Only: LOO Ridge Pearson r) ===")
    agg_c = df_c.groupby("feature").agg(
        n_langs=("real", "count"),
        mean_real=("real", "mean"),
        mean_cv=("cv", "mean"),
    ).reset_index()
    agg_c["diff"] = agg_c["mean_real"] - agg_c["mean_cv"]
    print(agg_c.sort_values("mean_real", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

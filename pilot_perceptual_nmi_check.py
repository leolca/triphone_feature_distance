#!/usr/bin/env python3
"""Paper A Check: Verify perceptual feature weighting excess using
(1) Normalized Mutual Information NMI = I(d1;d2) / min(H(d1), H(d2)), and
(2) Fixed 12-bin equal-width discretization on [0, max_dist]."""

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
from pilot_perceptual_weights import fit_perceptual_weights


def build_fixed_bin_matrix(segs_list, fdc: FeatureDistanceCache, weights: np.ndarray, n_bins: int = 12):
    vecs = np.array([fdc.seg_to_vec(s) for s in segs_list], dtype=np.float64)
    diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
    raw = diff @ weights
    mx = raw.max()
    if mx == 0:
        return np.zeros_like(raw, dtype=np.int32)
    # Fixed n_bins equal-width bins over [0, mx]
    binned = np.minimum((raw / mx * n_bins).astype(np.int32), n_bins - 1)
    return binned


def compute_mi_nmi(word_idx_counts, dmat: np.ndarray):
    pair_counts = Counter()
    total = 0
    for idxs, count in word_idx_counts:
        L = len(idxs)
        if L < 3:
            continue
        for i in range(L - 2):
            d1 = int(dmat[idxs[i], idxs[i + 1]])
            d2 = int(dmat[idxs[i + 1], idxs[i + 2]])
            pair_counts[(d1, d2)] += count
            total += count
    if total == 0:
        return 0.0, 0.0

    counts = np.array(list(pair_counts.values()), dtype=np.float64)
    probs = counts / total
    h_joint = float(-np.sum(probs * np.log2(probs)))

    d1_counts = Counter()
    d2_counts = Counter()
    for (d1, d2), c in pair_counts.items():
        d1_counts[d1] += c
        d2_counts[d2] += c
    p1 = np.array(list(d1_counts.values()), dtype=np.float64) / total
    p2 = np.array(list(d2_counts.values()), dtype=np.float64) / total
    h1 = float(-np.sum(p1 * np.log2(p1)))
    h2 = float(-np.sum(p2 * np.log2(p2)))
    mi = h1 + h2 - h_joint
    denom = min(h1, h2)
    nmi = mi / denom if denom > 0 else 0.0
    return mi, nmi


def make_cv_shuffled_words(word_idx_counts, is_vowel_arr, rng):
    shuf = []
    for idxs, count in word_idx_counts:
        c_pool = [x for x in idxs if not is_vowel_arr[x]]
        v_pool = [x for x in idxs if is_vowel_arr[x]]
        if len(c_pool) > 1:
            rng.shuffle(c_pool)
        if len(v_pool) > 1:
            rng.shuffle(v_pool)
        ci = vi = 0
        out = []
        for x in idxs:
            if is_vowel_arr[x]:
                out.append(v_pool[vi]); vi += 1
            else:
                out.append(c_pool[ci]); ci += 1
        shuf.append((out, count))
    return shuf


def main():
    fdc = FeatureDistanceCache()
    w_mn, _ = fit_perceptual_weights(fdc)
    w_ham = np.ones_like(w_mn)
    w_mix = 0.5 * w_mn + 0.5 * w_ham

    rng = np.random.default_rng(42)
    w_rands = [rng.permutation(w_mn) for _ in range(5)]

    rows = []
    n_cv_seeds = 5

    for code, name, family, mode in LANGUAGES:
        path = os.path.join("data", "ud", f"{code}.conllu")
        if not os.path.exists(path):
            continue
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)

        word_seg_counts = []
        seg_set = set()
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) >= 3:
                word_seg_counts.append((segs, count))
                seg_set.update(segs)

        segs_list = sorted(seg_set)
        s_to_i = {s: i for i, s in enumerate(segs_list)}
        is_vowel = np.array([fdc.seg_to_vec(s)[0] == 1 for s in segs_list], dtype=bool)
        word_idx_counts = [([s_to_i[s] for s in segs], c) for segs, c in word_seg_counts]
        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(n_cv_seeds)]

        def eval_w(w_vec):
            dmat = build_fixed_bin_matrix(segs_list, fdc, w_vec, n_bins=12)
            mi_r, nmi_r = compute_mi_nmi(word_idx_counts, dmat)
            res_cv = [compute_mi_nmi(cw, dmat) for cw in cv_lists]
            mi_c = float(np.mean([x[0] for x in res_cv]))
            nmi_c = float(np.mean([x[1] for x in res_cv]))
            return mi_r - mi_c, nmi_r - nmi_c

        dI_h, dN_h = eval_w(w_ham)
        dI_m, dN_m = eval_w(w_mn)
        dI_x, dN_x = eval_w(w_mix)
        rand_res = [eval_w(wr) for wr in w_rands]
        dI_r = float(np.mean([x[0] for x in rand_res]))
        dN_r = float(np.mean([x[1] for x in rand_res]))

        rows.append({
            "code": code,
            "dI12_ham": round(dI_h, 4),
            "dI12_mn": round(dI_m, 4),
            "dI12_mix": round(dI_x, 4),
            "dI12_rand": round(dI_r, 4),
            "dNMI_ham": round(dN_h, 4),
            "dNMI_mn": round(dN_m, 4),
            "dNMI_mix": round(dN_x, 4),
            "dNMI_rand": round(dN_r, 4),
        })

    df = pd.DataFrame(rows)
    print("\n=== Fixed 12-Bin Delta I (bits) and Delta NMI across 17 languages ===")
    print(df.to_string(index=False))

    print("\nSummary Means:")
    print(f"  12-bin Delta I : Ham={df['dI12_ham'].mean():.4f}, MN={df['dI12_mn'].mean():.4f}, Mix={df['dI12_mix'].mean():.4f}, Rand={df['dI12_rand'].mean():.4f}")
    print(f"  12-bin Delta NMI: Ham={df['dNMI_ham'].mean():.4f}, MN={df['dNMI_mn'].mean():.4f}, Mix={df['dNMI_mix'].mean():.4f}, Rand={df['dNMI_rand'].mean():.4f}")

    for metric_prefix, label in [("dI12", "12-bin Delta I"), ("dNMI", "12-bin Delta NMI")]:
        print(f"\nWilcoxon ({label}):")
        for a, b in [("mn", "ham"), ("mix", "ham"), ("mn", "rand"), ("mix", "rand")]:
            ca, cb = f"{metric_prefix}_{a}", f"{metric_prefix}_{b}"
            w_s, p_v = stats.wilcoxon(df[ca], df[cb], alternative="greater")
            nw = int((df[ca] > df[cb]).sum())
            print(f"  {a:4s} > {b:4s}: W={w_s:5.1f}, p={p_v:.3e} ({nw}/17 higher)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paper A Pilot: Does Hani's perceptually weighted feature metric d_w strengthen
triphone sequential coupling I(d1; d2) beyond C/V alternation and random weights?"""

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


def build_dist_matrix(segs_list, fdc: FeatureDistanceCache, weights: np.ndarray):
    """Precompute pairwise rounded weighted distances (0..24 scale) for fast triphone lookup."""
    n = len(segs_list)
    vecs = np.array([fdc.seg_to_vec(s) for s in segs_list], dtype=np.float64)
    # Diff: (n, n, 24)
    diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
    # Weighted sum; since mean(weights) == 1.0, max possible is 24.0
    dmat = np.rint(diff @ weights).astype(np.int32)
    return dmat


def compute_mi_for_words(word_idx_counts, dmat: np.ndarray):
    """Compute joint entropy H(d1, d2) and MI I(d1; d2) in bits from integer-binned distances."""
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
    return h_joint, mi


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
    # 5 random permutations of w_mn for Takahashi check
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

        # Precompute CV-shuffled word lists
        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(n_cv_seeds)]

        def eval_weights(w_vec):
            dmat = build_dist_matrix(segs_list, fdc, w_vec)
            _, mi_real = compute_mi_for_words(word_idx_counts, dmat)
            mi_cvs = [compute_mi_for_words(cw, dmat)[1] for cw in cv_lists]
            mi_cv = float(np.mean(mi_cvs))
            return mi_real, mi_cv, mi_real - mi_cv

        r_h, c_h, d_h = eval_weights(w_ham)
        r_m, c_m, d_m = eval_weights(w_mn)
        r_x, c_x, d_x = eval_weights(w_mix)
        rand_deltas = [eval_weights(wr)[2] for wr in w_rands]
        d_rand = float(np.mean(rand_deltas))

        rows.append({
            "code": code,
            "language": name,
            "dI_ham": round(d_h, 4),
            "dI_mn": round(d_m, 4),
            "dI_mix": round(d_x, 4),
            "dI_rand": round(d_rand, 4),
            "I_real_ham": round(r_h, 4),
            "I_real_mn": round(r_m, 4),
        })

    df = pd.DataFrame(rows)
    print("\n=== Triphone Sequential Coupling Excess (Delta I = I_real - I_CV, in bits) ===")
    print(df.to_string(index=False))

    print("\nSummary (Mean Delta I across 17 languages):")
    for col in ["dI_ham", "dI_mn", "dI_mix", "dI_rand"]:
        print(f"  {col:8s}: {df[col].mean():.4f} bits")

    for name_a, col_a, name_b, col_b in [
        ("MN", "dI_mn", "Hamming", "dI_ham"),
        ("Mix", "dI_mix", "Hamming", "dI_ham"),
        ("MN", "dI_mn", "RandPerm", "dI_rand"),
        ("Mix", "dI_mix", "RandPerm", "dI_rand"),
    ]:
        w_stat, p_val = stats.wilcoxon(df[col_a], df[col_b], alternative="greater")
        n_win = int((df[col_a] > df[col_b]).sum())
        print(f"  Wilcoxon {name_a:4s} > {name_b:8s}: W={w_stat:5.1f}, p={p_val:.3e} ({n_win}/17 higher)")


if __name__ == "__main__":
    main()

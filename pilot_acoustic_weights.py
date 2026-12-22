#!/usr/bin/env python3
"""Paper A: Fit Hani's weighted PanPhon feature metric to full-inventory
VoxCommunis acoustic distances (LDA-MFCC Euclidean & Symmetric Itakura-Saito)
across 14 languages, test Leave-One-Language-Out (LOLO) generalization,
and evaluate 12-bin triphone sequential coupling Delta NMI."""

import os
import numpy as np
import pandas as pd
from scipy import optimize, stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_perceptual_nmi_check import (
    build_fixed_bin_matrix,
    compute_mi_nmi,
    make_cv_shuffled_words,
)

VXC_CODES = [c for c, _, _, _ in LANGUAGES]


def compute_pair_tables(data):
    """Build per-language (X_feat_diff, d_mfcc, d_is) arrays."""
    tables = {}
    for code in VXC_CODES:
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)

        n = len(vecs)
        tri = np.triu_indices(n, k=1)
        X = np.abs(vecs[:, None, :] - vecs[None, :, :])[tri]

        d_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)[tri]
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        d_is = 0.5 * (is_mat + is_mat.T)[tri]

        # Rank-transform or z-score target within language for cross-language pooling
        d_mfcc_z = (d_mfcc - d_mfcc.mean()) / (d_mfcc.std() + 1e-12)
        # Log1p compresses heavy IS tails before z-scoring
        d_is_log = np.log1p(d_is)
        d_is_z = (d_is_log - d_is_log.mean()) / (d_is_log.std() + 1e-12)

        tables[code] = {
            "X": X,
            "d_mfcc": d_mfcc,
            "d_is": d_is,
            "d_mfcc_z": d_mfcc_z,
            "d_is_z": d_is_z,
        }
    return tables


def fit_nnls(X_list, y_list, lam=5.0):
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    # Shift y to be non-negative so NNLS doesn't collapse weights
    y_pos = y - y.min()
    X_aug = np.vstack([X, np.sqrt(lam) * np.eye(X.shape[1])])
    y_aug = np.concatenate([y_pos, np.zeros(X.shape[1])])
    w, _ = optimize.nnls(X_aug, y_aug)
    if w.mean() > 0:
        w = w / w.mean()
    return w


def main():
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    rng = np.random.default_rng(42)

    for target_key, raw_key, label in [
        ("d_mfcc_z", "d_mfcc", "LDA-MFCC Euclidean"),
        ("d_is_z", "d_is", "Symmetric Itakura-Saito"),
    ]:
        print(f"\n================ {label} (LOLO Cross-Validation, 14 Languages) ================")
        rows = []
        for hold in VXC_CODES:
            X_tr = [tables[c]["X"] for c in VXC_CODES if c != hold]
            y_tr = [tables[c][target_key] for c in VXC_CODES if c != hold]
            w = fit_nnls(X_tr, y_tr, lam=10.0)

            X_te = tables[hold]["X"]
            y_te = tables[hold][raw_key]
            rho_ham, _ = stats.spearmanr(X_te.sum(axis=1), y_te)
            rho_w, _ = stats.spearmanr(X_te @ w, y_te)
            perm_rhos = [stats.spearmanr(X_te @ rng.permutation(w), y_te)[0] for _ in range(30)]
            rows.append({
                "code": hold,
                "rho_ham": round(float(rho_ham), 3),
                "rho_w": round(float(rho_w), 3),
                "rho_rand": round(float(np.mean(perm_rhos)), 3),
            })
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        w1, p1 = stats.wilcoxon(df["rho_w"], df["rho_ham"], alternative="greater")
        w2, p2 = stats.wilcoxon(df["rho_w"], df["rho_rand"], alternative="greater")
        print(f"Means: Hamming={df['rho_ham'].mean():.3f}, LOLO-Weighted={df['rho_w'].mean():.3f}, RandPerm={df['rho_rand'].mean():.3f}")
        print(f"Wilcoxon LOLO-Weighted > Hamming : W={w1:.1f}, p={p1:.3e} ({(df['rho_w'] > df['rho_ham']).sum()}/14)")
        print(f"Wilcoxon LOLO-Weighted > RandPerm: W={w2:.1f}, p={p2:.3e} ({(df['rho_w'] > df['rho_rand']).sum()}/14)")

    # Fit universal pooled weights on all 14 languages
    w_mfcc = fit_nnls([tables[c]["X"] for c in VXC_CODES], [tables[c]["d_mfcc_z"] for c in VXC_CODES], lam=10.0)
    w_is = fit_nnls([tables[c]["X"] for c in VXC_CODES], [tables[c]["d_is_z"] for c in VXC_CODES], lam=10.0)

    print("\n=== Top Universal Acoustic PanPhon Weights (normalized mean = 1.0) ===")
    w_df = pd.DataFrame({"feature": feat_names, "w_MFCC": w_mfcc, "w_IS": w_is})
    print(w_df.sort_values("w_MFCC", ascending=False).head(14).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Test 12-bin Triphone Delta NMI on all 14 VoxCommunis languages
    print("\n=== Triphone 12-bin Delta NMI (14 Languages): Hamming vs Acoustic Weights vs RandPerm ===")
    w_ham = np.ones(len(feat_names))
    w_rands = [rng.permutation(w_mfcc) for _ in range(5)]
    lang_map = {c: (n, f, m) for c, n, f, m in LANGUAGES}

    nmi_rows = []
    for code in VXC_CODES:
        name, family, mode = lang_map[code]
        path = os.path.join("data", "ud", f"{code}.conllu")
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
        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(5)]

        def eval_nmi(w_vec):
            dmat = build_fixed_bin_matrix(segs_list, fdc, w_vec, n_bins=12)
            _, nmi_r = compute_mi_nmi(word_idx_counts, dmat)
            nmi_c = float(np.mean([compute_mi_nmi(cw, dmat)[1] for cw in cv_lists]))
            return nmi_r - nmi_c

        d_ham = eval_nmi(w_ham)
        d_mfcc = eval_nmi(w_mfcc)
        d_is = eval_nmi(w_is)
        d_rand = float(np.mean([eval_nmi(wr) for wr in w_rands]))
        nmi_rows.append({
            "code": code,
            "dNMI_ham": round(d_ham, 4),
            "dNMI_mfcc": round(d_mfcc, 4),
            "dNMI_is": round(d_is, 4),
            "dNMI_rand": round(d_rand, 4),
        })

    ndf = pd.DataFrame(nmi_rows)
    print(ndf.to_string(index=False))
    print(f"Means: Ham={ndf['dNMI_ham'].mean():.4f}, MFCC_W={ndf['dNMI_mfcc'].mean():.4f}, IS_W={ndf['dNMI_is'].mean():.4f}, Rand={ndf['dNMI_rand'].mean():.4f}")
    for a, b in [("mfcc", "ham"), ("is", "ham"), ("mfcc", "rand"), ("is", "rand")]:
        w_s, p_v = stats.wilcoxon(ndf[f"dNMI_{a}"], ndf[f"dNMI_{b}"], alternative="greater")
        nw = int((ndf[f"dNMI_{a}"] > ndf[f"dNMI_{b}"]).sum())
        print(f"  Wilcoxon {a:4s} > {b:4s}: W={w_s:5.1f}, p={p_v:.3e} ({nw}/14 higher)")


if __name__ == "__main__":
    main()

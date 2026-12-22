#!/usr/bin/env python3
"""Export data for the 3 Paper A heatmaps:
1) 17x24 per-language learned acoustic weights
2) 37x37 Korean phone-by-phone distance matrices (LDA-MFCC, LOLO d_w, Hamming)
3) 12x12 2D quantile triphone log2(P_real / P_CV) under Direct IS and Unweighted L1."""

import os
import numpy as np
import pandas as pd

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_acoustic_weights import compute_pair_tables
from pilot_perceptual_nmi_check import make_cv_shuffled_words
from run_paperA_revisions import fit_nnls_equal_lang


def main():
    os.makedirs("results", exist_ok=True)
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}
    mds = pd.read_csv("results/paperA_mds_langs.csv").set_index("code")

    # 1. Per-language learned LDA-MFCC weights (17 x 24)
    hm1_rows = []
    for code in codes:
        name, _, _ = lang_info[code]
        w_loc = fit_nnls_equal_lang([tables[code]["X"]], [tables[code]["d_mfcc_z"]], lam=0.1, center=True)
        for k, fn in enumerate(feat_names):
            hm1_rows.append({
                "code": code,
                "language": name,
                "mds1": float(mds.loc[code, "mds1"]),
                "feature": fn,
                "weight": float(w_loc[k]),
            })
    pd.DataFrame(hm1_rows).to_csv("results/paperA_hm1_weights.csv", index=False)

    # 2. Korean (ko, 37 phones) phone-by-phone distance matrices
    code = "ko"
    phones = list(data[f"{code}_phones"])
    vecs = data[f"{code}_panphon"].astype(np.float64)
    mu = data[f"{code}_lda_mu"].astype(np.float64)
    w_lolo_ko = fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != code],
                                    [tables[c]["d_mfcc_z"] for c in codes if c != code], lam=0.1, center=True)

    # Sort phones via Optimal Leaf Ordering on the reference Acoustic LDA-MFCC matrix
    from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
    from scipy.spatial.distance import squareform
    D_mfcc_raw = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
    Z = linkage(squareform(D_mfcc_raw, checks=False), method="average")
    Z_opt = optimal_leaf_ordering(Z, squareform(D_mfcc_raw, checks=False))
    order = list(leaves_list(Z_opt))
    phones_ord = [phones[i] for i in order]
    vecs_ord = vecs[order]
    mu_ord = mu[order]

    diff = np.abs(vecs_ord[:, None, :] - vecs_ord[None, :, :])
    D_ham = (diff > 0).sum(axis=2).astype(np.float64)
    D_dw = np.tensordot(diff, w_lolo_ko, axes=([2], [0]))
    D_mfcc = np.linalg.norm(mu_ord[:, None, :] - mu_ord[None, :, :], axis=2)

    # Normalize each matrix to [0, 1] by its max for side-by-side heatmap comparison
    hm2_rows = []
    for mname, D in [("A. Acoustic LDA-MFCC", D_mfcc), ("B. LOLO Weighted (d_w)", D_dw), ("C. Unweighted Hamming", D_ham)]:
        Dn = D / (D.max() + 1e-12)
        for i, p1 in enumerate(phones_ord):
            for j, p2 in enumerate(phones_ord):
                hm2_rows.append({"metric": mname, "i": i, "j": j, "p1": p1, "p2": p2, "dist": float(Dn[i, j])})
    pd.DataFrame(hm2_rows).to_csv("results/paperA_hm2_korean.csv", index=False)

    # 3. 2D (d1, d2) quantile log2(P_real / P_CV) heatmaps for Korean (ko) and Portuguese (pt)
    rng = np.random.default_rng(42)
    hm3_rows = []
    for code in ("ko", "pt"):
        name, _, mode = lang_info[code]
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs_l = data[f"{code}_panphon"].astype(np.float64)
        spec_l = data[f"{code}_mel_spec"].astype(np.float64)
        is_vowel = np.array([vecs_l[i, 0] == 1 for i in range(len(ac_phones))], dtype=bool)
        diff_l = np.abs(vecs_l[:, None, :] - vecs_l[None, :, :])
        D_l1_l = diff_l.sum(axis=2)
        ratio_l = spec_l[:, None, :] / spec_l[None, :, :]
        is_mat_l = np.mean(ratio_l - np.log(ratio_l) - 1.0, axis=2)
        D_is_l = np.log1p(0.5 * (is_mat_l + is_mat_l.T))

        path = os.path.join("data", "ud", f"{code}.conllu")
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)
        word_idx_counts = []
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) >= 3 and all(s in ac_to_i for s in segs):
                word_idx_counts.append(([ac_to_i[s] for s in segs], count))
        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(20)]
        tri = np.triu_indices(len(ac_phones), k=1)

        for mlabel, D_raw in [("Unweighted L1", D_l1_l), ("Direct Itakura-Saito", D_is_l)]:
            edges = np.quantile(D_raw[tri], np.linspace(0, 1, 13))
            dm = np.searchsorted(edges[1:-1], D_raw, side="right").astype(np.int32)

            def get_mat(wlist):
                mat = np.zeros((12, 12), dtype=np.float64)
                for idxs, c in wlist:
                    for i in range(len(idxs) - 2):
                        mat[dm[idxs[i], idxs[i + 1]], dm[idxs[i + 1], idxs[i + 2]]] += c
                return (mat + 1.0) / (mat.sum() + 144.0)

            p_real = get_mat(word_idx_counts)
            p_cv = np.mean([get_mat(cw) for cw in cv_lists], axis=0)
            log_ratio = np.log2(p_real / p_cv)
            for b1 in range(12):
                for b2 in range(12):
                    hm3_rows.append({
                        "language": name,
                        "metric": mlabel,
                        "d1": b1 + 1,
                        "d2": b2 + 1,
                        "log2_ratio": float(np.clip(log_ratio[b1, b2], -1.5, 1.5)),
                    })
    pd.DataFrame(hm3_rows).to_csv("results/paperA_hm3_triphones.csv", index=False)
    print("Exported all 3 heatmap CSVs cleanly!")


if __name__ == "__main__":
    main()

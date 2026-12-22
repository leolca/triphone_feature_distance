#!/usr/bin/env python3
"""Export full 17-language Paper A results (20 C/V-shuffle seeds, 50 weight-perm seeds)
to CSVs in results/ for ggplot2 plotting and manuscript tables."""

import os
import numpy as np
import pandas as pd
from scipy import spatial, stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_acoustic_weights import compute_pair_tables, fit_nnls
from pilot_paperA_direct_and_mds import bin_matrix, classical_mds, mean_adj_dist
from pilot_perceptual_nmi_check import compute_mi_nmi, make_cv_shuffled_words


def main():
    os.makedirs("results", exist_ok=True)
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}
    rng = np.random.default_rng(42)

    # 1. LOLO RSA & Procrustes
    lolo_rows = []
    proc_rows = []
    lang_w_mfcc = []
    lang_w_is = []

    for code in codes:
        name, family, _ = lang_info[code]
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)

        w_loc_m = fit_nnls([tables[code]["X"]], [tables[code]["d_mfcc_z"]], lam=10.0)
        w_loc_i = fit_nnls([tables[code]["X"]], [tables[code]["d_is_z"]], lam=10.0)
        lang_w_mfcc.append(w_loc_m)
        lang_w_is.append(w_loc_i)

        w_lolo_m = fit_nnls([tables[c]["X"] for c in codes if c != code], [tables[c]["d_mfcc_z"] for c in codes if c != code], lam=10.0)
        w_lolo_i = fit_nnls([tables[c]["X"] for c in codes if c != code], [tables[c]["d_is_z"] for c in codes if c != code], lam=10.0)

        X_te = tables[code]["X"]
        y_m = tables[code]["d_mfcc"]
        y_i = tables[code]["d_is"]

        rho_ham_m, _ = stats.spearmanr(X_te.sum(axis=1), y_m)
        rho_w_m, _ = stats.spearmanr(X_te @ w_lolo_m, y_m)
        rho_rand_m = float(np.mean([stats.spearmanr(X_te @ rng.permutation(w_lolo_m), y_m)[0] for _ in range(50)]))

        rho_ham_i, _ = stats.spearmanr(X_te.sum(axis=1), y_i)
        rho_w_i, _ = stats.spearmanr(X_te @ w_lolo_i, y_i)
        rho_rand_i = float(np.mean([stats.spearmanr(X_te @ rng.permutation(w_lolo_i), y_i)[0] for _ in range(50)]))

        lolo_rows.append({
            "code": code, "language": name, "family": family, "n_phones": len(vecs),
            "mfcc_ham": float(rho_ham_m), "mfcc_w": float(rho_w_m), "mfcc_rand": rho_rand_m,
            "is_ham": float(rho_ham_i), "is_w": float(rho_w_i), "is_rand": rho_rand_i,
        })

        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = diff.sum(axis=2)
        D_wm = np.tensordot(diff, w_lolo_m, axes=([2], [0]))
        D_wi = np.tensordot(diff, w_lolo_i, axes=([2], [0]))
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        c_mfcc, _ = classical_mds(D_mfcc, 2)
        c_is, _ = classical_mds(D_is, 2)
        c_ham, _ = classical_mds(D_ham, 2)
        c_wm, _ = classical_mds(D_wm, 2)
        c_wi, _ = classical_mds(D_wi, 2)

        _, _, disp_ham_m = spatial.procrustes(c_mfcc, c_ham)
        _, _, disp_wm_m = spatial.procrustes(c_mfcc, c_wm)
        _, _, disp_ham_i = spatial.procrustes(c_is, c_ham)
        _, _, disp_wi_i = spatial.procrustes(c_is, c_wi)

        proc_rows.append({
            "code": code, "language": name, "family": family, "n_phones": len(vecs),
            "disp_ham_mfcc": float(disp_ham_m), "disp_w_mfcc": float(disp_wm_m),
            "disp_ham_is": float(disp_ham_i), "disp_w_is": float(disp_wi_i),
        })

    pd.DataFrame(lolo_rows).to_csv("results/paperA_lolo_rsa.csv", index=False)
    pd.DataFrame(proc_rows).to_csv("results/paperA_procrustes.csv", index=False)

    # 2. Universal Pooled Weights + Per-Language Weight Matrix
    w_mfcc_univ = fit_nnls([tables[c]["X"] for c in codes], [tables[c]["d_mfcc_z"] for c in codes], lam=10.0)
    w_is_univ = fit_nnls([tables[c]["X"] for c in codes], [tables[c]["d_is_z"] for c in codes], lam=10.0)
    W_m_mat = np.array(lang_w_mfcc)
    W_i_mat = np.array(lang_w_is)

    pd.DataFrame({
        "feature": feat_names,
        "w_mfcc": w_mfcc_univ,
        "w_mfcc_sd": W_m_mat.std(axis=0),
        "w_is": w_is_univ,
        "w_is_sd": W_i_mat.std(axis=0),
    }).to_csv("results/paperA_weights.csv", index=False)

    # 3. 2D MDS of 17 languages by acoustic feature weights
    D_langs = np.linalg.norm(W_m_mat[:, None, :] - W_m_mat[None, :, :], axis=2)
    coords_langs, var_exp = classical_mds(D_langs, 2)
    mds_rows = []
    for i, code in enumerate(codes):
        name, family, _ = lang_info[code]
        fam_broad = "Indo-European" if family.startswith("Indo-European") else family
        mds_rows.append({
            "code": code, "language": name, "family": family, "family_broad": fam_broad,
            "mds1": float(coords_langs[i, 0]), "mds2": float(coords_langs[i, 1]),
            "var_exp": var_exp,
        })
    pd.DataFrame(mds_rows).to_csv("results/paperA_mds_langs.csv", index=False)

    # 4. Direct Acoustic Triphones (20 C/V-shuffle seeds, 20 rand-perm weight seeds)
    w_ham = np.ones(len(feat_names))
    w_rands = [rng.permutation(w_mfcc_univ) for _ in range(20)]
    tri_rows = []

    for code in codes:
        name, family, mode = lang_info[code]
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)

        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = diff.sum(axis=2)
        D_wm = np.tensordot(diff, w_mfcc_univ, axes=([2], [0]))
        D_wi = np.tensordot(diff, w_is_univ, axes=([2], [0]))
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        is_vowel = np.array([vecs[i, 0] == 1 for i in range(len(ac_phones))], dtype=bool)
        path = os.path.join("data", "ud", f"{code}.conllu")
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)

        word_idx_counts = []
        tot_toks = cov_toks = 0
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) < 3:
                continue
            tot_toks += count
            if all(s in ac_to_i for s in segs):
                cov_toks += count
                word_idx_counts.append(([ac_to_i[s] for s in segs], count))

        cov_pct = 100.0 * cov_toks / tot_toks if tot_toks else 0.0
        unrest_words = []
        for idxs, c in word_idx_counts:
            arr = list(idxs)
            rng.shuffle(arr)
            unrest_words.append((arr, c))

        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(20)]

        def dnmi(D_raw):
            dm = bin_matrix(D_raw, 12)
            _, nr = compute_mi_nmi(word_idx_counts, dm)
            nc = float(np.mean([compute_mi_nmi(cw, dm)[1] for cw in cv_lists]))
            return nr - nc

        dnmi_rand = float(np.mean([dnmi(np.tensordot(diff, wr, axes=([2], [0]))) for wr in w_rands]))

        tri_rows.append({
            "code": code, "language": name, "family": family,
            "cov_pct": cov_pct,
            "e_mfcc_real": mean_adj_dist(word_idx_counts, D_mfcc),
            "e_mfcc_unrest": mean_adj_dist(unrest_words, D_mfcc),
            "e_is_real": mean_adj_dist(word_idx_counts, D_is),
            "e_is_unrest": mean_adj_dist(unrest_words, D_is),
            "dnmi_ham": dnmi(D_ham),
            "dnmi_wmfcc": dnmi(D_wm),
            "dnmi_wis": dnmi(D_wi),
            "dnmi_wrand": dnmi_rand,
            "dnmi_dir_mfcc": dnmi(D_mfcc),
            "dnmi_dir_is": dnmi(D_is),
        })

    pd.DataFrame(tri_rows).to_csv("results/paperA_direct_triphones.csv", index=False)
    print("All Paper A CSVs exported cleanly!")


if __name__ == "__main__":
    main()

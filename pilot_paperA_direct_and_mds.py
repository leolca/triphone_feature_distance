#!/usr/bin/env python3
"""Paper A Refinement:
1) Direct acoustic distances (LDA-MFCC & Symmetric Itakura-Saito) on triphones
   (E[d] vs unrestricted shuffle, and 12-bin Delta NMI vs C/V shuffle).
2) Classical MDS & Procrustes alignment between 2D acoustic maps and PanPhon maps,
   plus 2D MDS of the 17 languages' acoustic feature-weight profiles."""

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
from pilot_perceptual_nmi_check import compute_mi_nmi, make_cv_shuffled_words


def classical_mds(D: np.ndarray, n_components: int = 2):
    """Classical (Torgerson) MDS from pairwise distance matrix D."""
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    pos = np.maximum(eigvals[:n_components], 0.0)
    coords = eigvecs[:, :n_components] * np.sqrt(pos)
    total_pos = np.sum(np.maximum(eigvals, 0.0))
    var_exp = float(np.sum(pos) / total_pos) if total_pos > 0 else 0.0
    return coords, var_exp


def bin_matrix(raw: np.ndarray, n_bins: int = 12):
    mx = raw.max()
    if mx <= 0:
        return np.zeros_like(raw, dtype=np.int32)
    return np.minimum((raw / mx * n_bins).astype(np.int32), n_bins - 1)


def mean_adj_dist(word_idx_counts, dmat: np.ndarray):
    total_d = 0.0
    total_n = 0
    for idxs, count in word_idx_counts:
        for i in range(len(idxs) - 1):
            total_d += dmat[idxs[i], idxs[i + 1]] * count
            total_n += count
    return total_d / total_n if total_n > 0 else 0.0


def main():
    fdc = FeatureDistanceCache()
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    rng = np.random.default_rng(42)

    # Universal weights (from all 17)
    w_mfcc_univ = fit_nnls([tables[c]["X"] for c in codes], [tables[c]["d_mfcc_z"] for c in codes], lam=10.0)
    w_is_univ = fit_nnls([tables[c]["X"] for c in codes], [tables[c]["d_is_z"] for c in codes], lam=10.0)

    # 1. Procrustes alignment: 2D Acoustic MDS vs 2D Hamming MDS vs 2D Weighted MDS
    proc_rows = []
    lang_w_mfcc = []
    for code in codes:
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)

        # Fit per-language weights for MDS of languages
        w_loc = fit_nnls([tables[code]["X"]], [tables[code]["d_mfcc_z"]], lam=10.0)
        lang_w_mfcc.append(w_loc)

        # LOLO weights for fair out-of-sample Procrustes
        w_lolo_m = fit_nnls([tables[c]["X"] for c in codes if c != code], [tables[c]["d_mfcc_z"] for c in codes if c != code], lam=10.0)
        w_lolo_i = fit_nnls([tables[c]["X"] for c in codes if c != code], [tables[c]["d_is_z"] for c in codes if c != code], lam=10.0)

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
            "code": code,
            "n_phones": len(vecs),
            "disp_ham_vs_MFCC": round(float(disp_ham_m), 3),
            "disp_w_vs_MFCC": round(float(disp_wm_m), 3),
            "disp_ham_vs_IS": round(float(disp_ham_i), 3),
            "disp_w_vs_IS": round(float(disp_wi_i), 3),
        })

    pdf_proc = pd.DataFrame(proc_rows)
    print("=== 2D MDS Procrustes Disparity (Lower = Closer to Real Acoustic Map) ===")
    print(pdf_proc.to_string(index=False))
    w_p1, p_p1 = stats.wilcoxon(pdf_proc["disp_w_vs_MFCC"], pdf_proc["disp_ham_vs_MFCC"], alternative="less")
    w_p2, p_p2 = stats.wilcoxon(pdf_proc["disp_w_vs_IS"], pdf_proc["disp_ham_vs_IS"], alternative="less")
    print(f"MFCC Procrustes: Hamming={pdf_proc['disp_ham_vs_MFCC'].mean():.3f} -> LOLO-W={pdf_proc['disp_w_vs_MFCC'].mean():.3f} "
          f"(W={w_p1:.1f}, p={p_p1:.3e}, {(pdf_proc['disp_w_vs_MFCC'] < pdf_proc['disp_ham_vs_MFCC']).sum()}/17 lower)")
    print(f"IS   Procrustes: Hamming={pdf_proc['disp_ham_vs_IS'].mean():.3f} -> LOLO-W={pdf_proc['disp_w_vs_IS'].mean():.3f} "
          f"(W={w_p2:.1f}, p={p_p2:.3e}, {(pdf_proc['disp_w_vs_IS'] < pdf_proc['disp_ham_vs_IS']).sum()}/17 lower)")

    # 2. 2D MDS of the 17 languages' acoustic feature-weight vectors
    W_mat = np.array(lang_w_mfcc)
    D_langs = np.linalg.norm(W_mat[:, None, :] - W_mat[None, :, :], axis=2)
    coords_langs, var_exp = classical_mds(D_langs, 2)
    print(f"\n=== 2D MDS of 17 Languages by Acoustic Feature Weights (Var explained: {var_exp:.1%}) ===")
    for i, (code, name, family, _) in enumerate(LANGUAGES):
        print(f"  {code:3s} ({family:26s}): ({coords_langs[i,0]:+.2f}, {coords_langs[i,1]:+.2f})")

    # 3. Direct Acoustic Distances on Triphones
    print("\n=== Direct Acoustic Triphone Analysis (Words 100% Covered by Acoustic Inventory) ===")
    tri_rows = []
    for code, name, family, mode in LANGUAGES:
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)

        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = diff.sum(axis=2)
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        is_vowel = np.array([vecs[i, 0] == 1 for i in range(len(ac_phones))], dtype=bool)

        path = os.path.join("data", "ud", f"{code}.conllu")
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)

        word_idx_counts = []
        tot_toks = 0
        cov_toks = 0
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) < 3:
                continue
            tot_toks += count
            if all(s in ac_to_i for s in segs):
                cov_toks += count
                word_idx_counts.append(([ac_to_i[s] for s in segs], count))

        cov_pct = 100.0 * cov_toks / tot_toks if tot_toks else 0.0

        # Unrestricted shuffle (1 seed) for E[d]
        unrest_words = []
        for idxs, c in word_idx_counts:
            arr = list(idxs)
            rng.shuffle(arr)
            unrest_words.append((arr, c))

        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(5)]

        e_mfcc_r = mean_adj_dist(word_idx_counts, D_mfcc)
        e_mfcc_u = mean_adj_dist(unrest_words, D_mfcc)
        e_is_r = mean_adj_dist(word_idx_counts, D_is)
        e_is_u = mean_adj_dist(unrest_words, D_is)

        def dnmi(D_raw):
            dm = bin_matrix(D_raw, 12)
            _, nr = compute_mi_nmi(word_idx_counts, dm)
            nc = float(np.mean([compute_mi_nmi(cw, dm)[1] for cw in cv_lists]))
            return nr - nc

        tri_rows.append({
            "code": code,
            "cov%": round(cov_pct, 1),
            "dE_MFCC": round(e_mfcc_r - e_mfcc_u, 3),
            "dE_IS": round(e_is_r - e_is_u, 3),
            "dNMI_Ham": round(dnmi(D_ham), 4),
            "dNMI_dirMFCC": round(dnmi(D_mfcc), 4),
            "dNMI_dirIS": round(dnmi(D_is), 4),
        })

    tdf = pd.DataFrame(tri_rows)
    print(tdf.to_string(index=False))
    print("\nSummary (Direct Acoustic Triphones):")
    print(f"  Mean cov%     : {tdf['cov%'].mean():.1f}%")
    print(f"  E[d_MFCC] real > shuf: {(tdf['dE_MFCC'] > 0).sum()}/17 (mean {tdf['dE_MFCC'].mean():+.3f})")
    print(f"  E[d_IS]   real > shuf: {(tdf['dE_IS'] > 0).sum()}/17 (mean {tdf['dE_IS'].mean():+.3f})")
    print(f"  Mean 12-bin dNMI: Ham={tdf['dNMI_Ham'].mean():.4f}, dirMFCC={tdf['dNMI_dirMFCC'].mean():.4f}, dirIS={tdf['dNMI_dirIS'].mean():.4f}")
    for col in ("dNMI_Ham", "dNMI_dirMFCC", "dNMI_dirIS"):
        w_z, p_z = stats.wilcoxon(tdf[col], np.zeros(len(tdf)), alternative="greater")
        print(f"  {col:12s} > 0: {(tdf[col] > 0).sum()}/17, W={w_z:.1f}, p={p_z:.3e}")


if __name__ == "__main__":
    main()

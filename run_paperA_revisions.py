#!/usr/bin/env python3
"""Comprehensive revision experiments for Paper A addressing M1-M11 and m1-m24."""

import os
import numpy as np
import pandas as pd
from scipy import optimize, spatial, stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_acoustic_weights import compute_pair_tables
from pilot_paperA_direct_and_mds import classical_mds, mean_adj_dist
from pilot_perceptual_nmi_check import compute_mi_nmi, make_cv_shuffled_words


def fit_nnls_equal_lang(X_list, y_list, lam=10.0, center=True):
    """Equal-language-weighted NNLS with optional within-language centering (intercept-free equivalent)."""
    Xw_list, yw_list = [], []
    for X, y in zip(X_list, y_list):
        n_pairs = len(y)
        wt = 1.0 / np.sqrt(max(n_pairs, 1))
        if center:
            Xc = X - X.mean(axis=0, keepdims=True)
            yc = y - y.mean()
            # Shift only by global min later? Actually centered NNLS can't shift negative y cleanly without intercept,
            # so we include an unconstrained intercept by centering X and y, OR fitting [X, 1] with w >= 0!
            Xw_list.append(Xc * wt)
            yw_list.append(yc * wt)
        else:
            Xw_list.append(X * wt)
            yw_list.append((y - y.min()) * wt)

    X_all = np.vstack(Xw_list)
    y_all = np.concatenate(yw_list)
    if center:
        # Since predictors and targets are centered per language, we solve min ||Xw - y||^2 + lam||w||^2 s.t. w >= 0
        # Add small positive offset or solve via lsq_linear with bounds=(0, inf)
        A = np.vstack([X_all, np.sqrt(lam) * np.eye(X_all.shape[1])])
        b = np.concatenate([y_all, np.zeros(X_all.shape[1])])
        res = optimize.lsq_linear(A, b, bounds=(0.0, np.inf))
        w = res.x
    else:
        A = np.vstack([X_all, np.sqrt(lam) * np.eye(X_all.shape[1])])
        b = np.concatenate([y_all, np.zeros(X_all.shape[1])])
        w, _ = optimize.nnls(A, b)

    if w.mean() > 0:
        w = w / w.mean()
    return w


def quantile_bin_matrix(raw: np.ndarray, n_bins: int = 12):
    """Equal-frequency (quantile) binning over off-diagonal pairs."""
    n = raw.shape[0]
    tri = np.triu_indices(n, k=1)
    vals = raw[tri]
    edges = np.quantile(vals, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    # Make edges strictly increasing if ties exist
    binned = np.searchsorted(edges[1:-1], raw, side="right")
    return binned.astype(np.int32)


def equal_width_bin_matrix(raw: np.ndarray, n_bins: int = 12):
    mx = raw.max()
    if mx <= 0:
        return np.zeros_like(raw, dtype=np.int32)
    return np.minimum((raw / mx * n_bins).astype(np.int32), n_bins - 1)


def bootstrap_ci(arr, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=np.float64)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def two_sided_wilcoxon(x, y=None):
    if y is None:
        res = stats.wilcoxon(x, alternative="two-sided")
    else:
        res = stats.wilcoxon(x, y, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def main():
    os.makedirs("results", exist_ok=True)
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}
    rng = np.random.default_rng(42)

    # --- M3, M6, M7, M8: LOLO RSA with L1 baseline, equal-lang centering, V-V / C-C / V-C splits, lambda sweep ---
    print("=== M7: Lambda Sweep (Equal-Lang Centered LOLO Mean Spearman rho) ===")
    for lam in [0.01, 0.1, 1.0, 10.0]:
        rhos_m, rhos_i = [], []
        for code in codes:
            wm = fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != code],
                                     [tables[c]["d_mfcc_z"] for c in codes if c != code], lam=lam, center=True)
            wi = fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != code],
                                     [tables[c]["d_is_z"] for c in codes if c != code], lam=lam, center=True)
            X_te = tables[code]["X"]
            rhos_m.append(stats.spearmanr(X_te @ wm, tables[code]["d_mfcc"])[0])
            rhos_i.append(stats.spearmanr(X_te @ wi, tables[code]["d_is"])[0])
        print(f"  lambda={lam:5.2f} -> MFCC mean rho={np.mean(rhos_m):.4f}, IS mean rho={np.mean(rhos_i):.4f}")

    # Use lam=0.1 (equal-language centered!) -> check weight stability across 17 LOLO fits
    lam_best = 0.1
    lolo_rows = []
    lolo_wm_dict, lolo_wi_dict = {}, {}
    wm_lolo_mat, wi_lolo_mat = [], []
    mds_var_rows = []

    for code in codes:
        name, family, _ = lang_info[code]
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)
        is_v = (vecs[:, 0] == 1)

        wm = fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != code],
                                 [tables[c]["d_mfcc_z"] for c in codes if c != code], lam=lam_best, center=True)
        wi = fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != code],
                                 [tables[c]["d_is_z"] for c in codes if c != code], lam=lam_best, center=True)
        lolo_wm_dict[code] = wm
        lolo_wi_dict[code] = wi
        wm_lolo_mat.append(wm)
        wi_lolo_mat.append(wi)

        n = len(vecs)
        tri_i, tri_j = np.triu_indices(n, k=1)
        vv_mask = is_v[tri_i] & is_v[tri_j]
        cc_mask = (~is_v[tri_i]) & (~is_v[tri_j])
        vc_mask = is_v[tri_i] != is_v[tri_j]

        X_te = tables[code]["X"]
        d_ham = (X_te > 0).sum(axis=1).astype(np.float64)
        d_l1 = X_te.sum(axis=1)
        d_wm = X_te @ wm
        d_wi = X_te @ wi
        y_m = tables[code]["d_mfcc"]
        y_i = tables[code]["d_is"]

        def r_sub(pred, targ, mask):
            if mask.sum() < 6 or np.std(pred[mask]) == 0:
                return np.nan
            return float(stats.spearmanr(pred[mask], targ[mask])[0])

        # Procrustes + MDS variance explained
        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham_mat = (diff > 0).sum(axis=2).astype(np.float64)
        D_l1_mat = diff.sum(axis=2)
        D_wm_mat = np.tensordot(diff, wm, axes=([2], [0]))
        D_wi_mat = np.tensordot(diff, wi, axes=([2], [0]))
        D_mfcc_mat = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is_mat = np.log1p(0.5 * (is_mat + is_mat.T))

        c_mfcc, ve_mfcc = classical_mds(D_mfcc_mat, 2)
        c_is, ve_is = classical_mds(D_is_mat, 2)
        c_ham, ve_ham = classical_mds(D_ham_mat, 2)
        c_l1, ve_l1 = classical_mds(D_l1_mat, 2)
        c_wm, ve_wm = classical_mds(D_wm_mat, 2)
        c_wi, ve_wi = classical_mds(D_wi_mat, 2)

        mds_var_rows.append({"code": code, "ve_mfcc": ve_mfcc, "ve_is": ve_is, "ve_ham": ve_ham, "ve_wm": ve_wm})

        lolo_rows.append({
            "code": code, "language": name, "family": family,
            "source": "MFA" if code in ("en", "de", "es") else "VoxCommunis",
            "n_phones": n,
            "mfcc_ham": r_sub(d_ham, y_m, np.ones_like(vv_mask)),
            "mfcc_l1": r_sub(d_l1, y_m, np.ones_like(vv_mask)),
            "mfcc_w": r_sub(d_wm, y_m, np.ones_like(vv_mask)),
            "mfcc_rand": float(np.mean([stats.spearmanr(X_te @ rng.permutation(wm), y_m)[0] for _ in range(50)])),
            "mfcc_vv_l1": r_sub(d_l1, y_m, vv_mask), "mfcc_vv_w": r_sub(d_wm, y_m, vv_mask),
            "mfcc_cc_l1": r_sub(d_l1, y_m, cc_mask), "mfcc_cc_w": r_sub(d_wm, y_m, cc_mask),
            "mfcc_vc_l1": r_sub(d_l1, y_m, vc_mask), "mfcc_vc_w": r_sub(d_wm, y_m, vc_mask),
            "is_ham": r_sub(d_ham, y_i, np.ones_like(vv_mask)),
            "is_l1": r_sub(d_l1, y_i, np.ones_like(vv_mask)),
            "is_w": r_sub(d_wi, y_i, np.ones_like(vv_mask)),
            "is_rand": float(np.mean([stats.spearmanr(X_te @ rng.permutation(wi), y_i)[0] for _ in range(50)])),
            "is_vv_l1": r_sub(d_l1, y_i, vv_mask), "is_vv_w": r_sub(d_wi, y_i, vv_mask),
            "is_cc_l1": r_sub(d_l1, y_i, cc_mask), "is_cc_w": r_sub(d_wi, y_i, cc_mask),
            "disp_ham_mfcc": float(spatial.procrustes(c_mfcc, c_ham)[2]),
            "disp_l1_mfcc": float(spatial.procrustes(c_mfcc, c_l1)[2]),
            "disp_w_mfcc": float(spatial.procrustes(c_mfcc, c_wm)[2]),
            "disp_ham_is": float(spatial.procrustes(c_is, c_ham)[2]),
            "disp_l1_is": float(spatial.procrustes(c_is, c_l1)[2]),
            "disp_w_is": float(spatial.procrustes(c_is, c_wi)[2]),
        })

    ldf = pd.DataFrame(lolo_rows)
    ldf.to_csv("results/paperA_rev_lolo.csv", index=False)

    print("\n=== M3 & M6: L1 Baseline & Within-Class RSA (Two-Sided Wilcoxon) ===")
    for label, c1, c2 in [
        ("All MFCC: LOLO-w vs Hamming", "mfcc_w", "mfcc_ham"),
        ("All MFCC: LOLO-w vs L1", "mfcc_w", "mfcc_l1"),
        ("All MFCC: LOLO-w vs Rand", "mfcc_w", "mfcc_rand"),
        ("V-V MFCC: LOLO-w vs L1", "mfcc_vv_w", "mfcc_vv_l1"),
        ("C-C MFCC: LOLO-w vs L1", "mfcc_cc_w", "mfcc_cc_l1"),
        ("V-C MFCC: LOLO-w vs L1", "mfcc_vc_w", "mfcc_vc_l1"),
        ("All IS  : LOLO-w vs Hamming", "is_w", "is_ham"),
        ("All IS  : LOLO-w vs L1", "is_w", "is_l1"),
        ("All IS  : LOLO-w vs Rand", "is_w", "is_rand"),
        ("V-V IS  : LOLO-w vs L1", "is_vv_w", "is_vv_l1"),
        ("C-C IS  : LOLO-w vs L1", "is_cc_w", "is_cc_l1"),
        ("Procrustes MFCC: w < L1", "disp_w_mfcc", "disp_l1_mfcc"),
        ("Procrustes IS  : w < L1", "disp_w_is", "disp_l1_is"),
    ]:
        sub = ldf[[c1, c2]].dropna()
        w_s, p_v = two_sided_wilcoxon(sub[c1], sub[c2])
        n_hi = int((sub[c1] > sub[c2]).sum()) if "<" not in label else int((sub[c1] < sub[c2]).sum())
        print(f"  {label:28s}: {sub[c1].mean():.3f} vs {sub[c2].mean():.3f} | {n_hi}/{len(sub)}, W={w_s:.1f}, two-sided p={p_v:.3e}")

    # Weight stability across 17 LOLO fits
    wm_lolo_mat = np.array(wm_lolo_mat)
    wi_lolo_mat = np.array(wi_lolo_mat)
    w_univ_m = fit_nnls_equal_lang([tables[c]["X"] for c in codes], [tables[c]["d_mfcc_z"] for c in codes], lam=lam_best, center=True)
    w_univ_i = fit_nnls_equal_lang([tables[c]["X"] for c in codes], [tables[c]["d_is_z"] for c in codes], lam=lam_best, center=True)
    pd.DataFrame({
        "feature": feat_names,
        "w_mfcc": w_univ_m, "w_mfcc_sd": wm_lolo_mat.std(axis=0),
        "w_is": w_univ_i, "w_is_sd": wi_lolo_mat.std(axis=0),
    }).to_csv("results/paperA_rev_weights.csv", index=False)

    print("\n=== M1 & M2 & M9 & M11: Sequential Feature Profile, Quantile Bins, Bin-Free Corr, LOLO Weights ===")
    # Evaluate: (a) quantile bins B=12, (b) equal-width B in [6,12,24], (c) binning-free |Spearman r| between d1,d2,
    # (d) LOLO weights in sequential test, (e) per-feature sequential MI I(phi_{t,k}; phi_{t+1,k}) excess!
    seq_rows = []
    feat_mi_excess = np.zeros((len(codes), len(feat_names)))

    for li, (code, name, family, mode) in enumerate(LANGUAGES):
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)
        is_vowel = np.array([vecs[i, 0] == 1 for i in range(len(ac_phones))], dtype=bool)

        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = (diff > 0).sum(axis=2).astype(np.float64)
        D_l1 = diff.sum(axis=2)
        D_wm_lolo = np.tensordot(diff, lolo_wm_dict[code], axes=([2], [0]))
        D_wi_lolo = np.tensordot(diff, lolo_wi_dict[code], axes=([2], [0]))
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        path = os.path.join("data", "ud", f"{code}.conllu")
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)

        word_idx_counts = []
        tot_toks = cov_toks = n_tri_kept = 0
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) < 3:
                continue
            tot_toks += count
            if all(s in ac_to_i for s in segs):
                cov_toks += count
                idxs = [ac_to_i[s] for s in segs]
                word_idx_counts.append((idxs, count))
                n_tri_kept += count * (len(idxs) - 2)

        cov_pct = 100.0 * cov_toks / tot_toks if tot_toks else 0.0
        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(10)]

        # Unrestricted shuffle for E[d]
        unrest_words = []
        for idxs, c in word_idx_counts:
            arr = list(idxs)
            rng.shuffle(arr)
            unrest_words.append((arr, c))

        def eval_seq(D_raw, use_quantile=False, n_bins=12):
            dm = quantile_bin_matrix(D_raw, n_bins) if use_quantile else equal_width_bin_matrix(D_raw, n_bins)
            _, nr = compute_mi_nmi(word_idx_counts, dm)
            ncs = [compute_mi_nmi(cw, dm)[1] for cw in cv_lists]
            return nr - float(np.mean(ncs)), float(np.std(ncs))

        # Binning-free Pearson |r| between (d1, d2)
        def eval_binfree_abs_r(D_raw):
            def get_r(wlist):
                d1s, d2s, ws = [], [], []
                for idxs, c in wlist:
                    for i in range(len(idxs) - 2):
                        d1s.append(D_raw[idxs[i], idxs[i + 1]])
                        d2s.append(D_raw[idxs[i + 1], idxs[i + 2]])
                        ws.append(c)
                d1s, d2s, ws = np.array(d1s), np.array(d2s), np.array(ws, dtype=np.float64)
                m1 = np.average(d1s, weights=ws); m2 = np.average(d2s, weights=ws)
                cov = np.average((d1s - m1) * (d2s - m2), weights=ws)
                v1 = np.average((d1s - m1)**2, weights=ws); v2 = np.average((d2s - m2)**2, weights=ws)
                return abs(cov / np.sqrt(v1 * v2)) if v1 > 0 and v2 > 0 else 0.0
            return get_r(word_idx_counts) - float(np.mean([get_r(cw) for cw in cv_lists[:5]]))

        # Per-feature adjacent MI excess I(phi_{t,k}; phi_{t+1,k})
        def feat_adj_mi(wlist, k):
            vals = vecs[:, k].astype(int)
            # Map {-1,0,1} -> {0,1,2}
            cnt = np.zeros((3, 3), dtype=np.float64)
            for idxs, c in wlist:
                for i in range(len(idxs) - 1):
                    cnt[vals[idxs[i]] + 1, vals[idxs[i + 1]] + 1] += c
            tot = cnt.sum()
            if tot == 0:
                return 0.0
            p = cnt / tot
            p1 = p.sum(axis=1, keepdims=True)
            p2 = p.sum(axis=0, keepdims=True)
            mask = p > 0
            return float(np.sum(p[mask] * np.log2(p[mask] / (p1 * p2)[mask])))

        for k in range(len(feat_names)):
            mi_r = feat_adj_mi(word_idx_counts, k)
            mi_c = float(np.mean([feat_adj_mi(cw, k) for cw in cv_lists[:5]]))
            feat_mi_excess[li, k] = mi_r - mi_c

        q_ham, q_ham_sd = eval_seq(D_ham, True, 12)
        q_l1, _ = eval_seq(D_l1, True, 12)
        q_wm, _ = eval_seq(D_wm_lolo, True, 12)
        q_wi, _ = eval_seq(D_wi_lolo, True, 12)
        q_dm, _ = eval_seq(D_mfcc, True, 12)
        q_di, _ = eval_seq(D_is, True, 12)

        ew_ham, _ = eval_seq(D_ham, False, 12)
        ew_l1, _ = eval_seq(D_l1, False, 12)
        ew_wm, _ = eval_seq(D_wm_lolo, False, 12)
        ew_wi, _ = eval_seq(D_wi_lolo, False, 12)
        ew_dm, _ = eval_seq(D_mfcc, False, 12)
        ew_di, _ = eval_seq(D_is, False, 12)

        seq_rows.append({
            "code": code, "language": name, "cov_pct": cov_pct, "n_triphones": n_tri_kept,
            "e_mfcc_real": mean_adj_dist(word_idx_counts, D_mfcc),
            "e_mfcc_unrest": mean_adj_dist(unrest_words, D_mfcc),
            "e_is_real": mean_adj_dist(word_idx_counts, D_is),
            "e_is_unrest": mean_adj_dist(unrest_words, D_is),
            "q_ham": q_ham, "q_l1": q_l1, "q_wm": q_wm, "q_wi": q_wi, "q_dm": q_dm, "q_di": q_di,
            "ew_ham": ew_ham, "ew_l1": ew_l1, "ew_wm": ew_wm, "ew_wi": ew_wi, "ew_dm": ew_dm, "ew_di": ew_di,
            "bf_ham": eval_binfree_abs_r(D_ham), "bf_l1": eval_binfree_abs_r(D_l1),
            "bf_wm": eval_binfree_abs_r(D_wm_lolo), "bf_wi": eval_binfree_abs_r(D_wi_lolo),
            "bf_dm": eval_binfree_abs_r(D_mfcc), "bf_di": eval_binfree_abs_r(D_is),
        })

    sdf = pd.DataFrame(seq_rows)
    sdf.to_csv("results/paperA_rev_seq.csv", index=False)

    print("\n=== M2: Quantile 12-bin Delta NMI vs Equal-Width 12-bin vs Binning-Free |r| ===")
    for prefix, title in [("q", "Quantile 12-bin dNMI"), ("ew", "Equal-Width 12-bin dNMI"), ("bf", "Binning-Free d|r|")]:
        print(f"  [{title}]")
        for m in ["ham", "l1", "wi", "wm", "di", "dm"]:
            vals = sdf[f"{prefix}_{m}"]
            w_s, p_v = two_sided_wilcoxon(vals)
            ci = bootstrap_ci(vals)
            print(f"    {m:4s}: mean={vals.mean():.4f} [{ci[0]:.4f}, {ci[1]:.4f}], >0: {(vals>0).sum()}/17, two-sided p={p_v:.2e}")

    print("\n=== M1: Measured Per-Feature Adjacent MI Excess (Top 12) vs Acoustic Weights ===")
    fmi_df = pd.DataFrame({
        "feature": feat_names,
        "seq_mi_excess": feat_mi_excess.mean(axis=0),
        "w_mfcc": w_univ_m,
        "w_is": w_univ_i,
    })
    fmi_df.to_csv("results/paperA_rev_feat_seq_profile.csv", index=False)
    print(fmi_df.sort_values("seq_mi_excess", ascending=False).head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    rho_seq_m, p_seq_m = stats.spearmanr(fmi_df["seq_mi_excess"], fmi_df["w_mfcc"])
    rho_seq_i, p_seq_i = stats.spearmanr(fmi_df["seq_mi_excess"], fmi_df["w_is"])
    print(f"  Correlation(Seq MI profile, w_MFCC) = rho={rho_seq_m:.3f} (p={p_seq_m:.3f})")
    print(f"  Correlation(Seq MI profile, w_IS)   = rho={rho_seq_i:.3f} (p={p_seq_i:.3f})")


if __name__ == "__main__":
    main()

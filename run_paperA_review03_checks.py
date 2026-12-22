#!/usr/bin/env python3
"""Diagnostic & sensitivity checks addressing Reviewer 3 (review03.md)."""

import os
from collections import Counter
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_acoustic_weights import compute_pair_tables
from pilot_perceptual_nmi_check import compute_mi_nmi, make_cv_shuffled_words
from run_paperA_revisions import fit_nnls_equal_lang, two_sided_wilcoxon, bootstrap_ci

MFA_CODES = {"en", "de", "es"}


def fit_nnls_fast(G_list, v_list, lam=0.1):
    """Exact fast NNLS from precomputed per-language (Xc^T Xc / n, Xc^T yc / n)."""
    G = sum(G_list) + lam * np.eye(G_list[0].shape[0])
    v = sum(v_list)
    R = linalg.cholesky(G, lower=False)
    rhs = linalg.solve_triangular(R.T, v, lower=True)
    w, _ = optimize.nnls(R, rhs)
    if w.mean() > 0:
        w = w / w.mean()
    return w


def eval_mds_eigen(D):
    """Return (neg_eig_frac, pos_2d_var_frac) for classical MDS."""
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals = np.linalg.eigvalsh(B)
    vals_desc = vals[::-1]
    abs_sum = np.sum(np.abs(vals_desc))
    neg_sum = np.sum(np.abs(vals_desc[vals_desc < 0]))
    pos_vals = np.maximum(vals_desc, 0.0)
    pos_sum = np.sum(pos_vals)
    neg_frac = float(neg_sum / abs_sum) if abs_sum > 0 else 0.0
    pos2d_frac = float((pos_vals[0] + pos_vals[1]) / pos_sum) if pos_sum > 0 else 0.0
    return neg_frac, pos2d_frac


def make_pos_cv_shuffled_words(words_counts, is_vowel_fn, rng):
    """Position-aware C/V shuffle: permutes segments sharing (C/V class, init/med/fin slot)."""
    pools = {}
    for w, c in words_counts.items():
        L = len(w)
        for idx, p in enumerate(w):
            slot = 0 if idx == 0 else (2 if idx == L - 1 else 1)
            key = (bool(is_vowel_fn(p)), slot)
            pools.setdefault(key, []).extend([p] * c)
    for k in pools:
        arr = np.array(pools[k], dtype=object)
        rng.shuffle(arr)
        pools[k] = arr
    ptrs = {k: 0 for k in pools}
    out = []
    for w, c in words_counts.items():
        L = len(w)
        for _ in range(c):
            nw = []
            for idx, p in enumerate(w):
                slot = 0 if idx == 0 else (2 if idx == L - 1 else 1)
                key = (bool(is_vowel_fn(p)), slot)
                nw.append(pools[key][ptrs[key]])
                ptrs[key] += 1
            out.append((tuple(nw), 1))
    return out


def nmi_from_joint(joint):
    total = np.sum(joint)
    if total <= 0:
        return 0.0
    p_j = joint[joint > 0] / total
    h_j = float(-np.sum(p_j * np.log2(p_j)))
    m1 = joint.sum(axis=1)
    m2 = joint.sum(axis=0)
    p1 = m1[m1 > 0] / total
    p2 = m2[m2 > 0] / total
    h1 = float(-np.sum(p1 * np.log2(p1)))
    h2 = float(-np.sum(p2 * np.log2(p2)))
    mi = h1 + h2 - h_j
    denom = min(h1, h2)
    return float(mi / denom) if denom > 0 else 0.0


def eval_12bin_nmi_multi(words_counts, phone_to_idx, D_dict, is_v_fn, n_seeds=100):
    """Vectorized 12-bin quantile Delta NMI under position-aware C/V shuffle across multiple D matrices."""
    valid = {w: c for w, c in words_counts.items() if len(w) >= 3 and all(p in phone_to_idx for p in w)}
    tri_idx, tri_w = [], []
    # Build flat token-level arrays for vectorized shuffling
    # For each word type (w, c), we have c copies of word of length L
    pos_phone = []
    pos_pool = []
    t_p0, t_p1, t_p2 = [], [], []
    offset = 0
    for w, c in valid.items():
        idxs = [phone_to_idx[p] for p in w]
        L = len(idxs)
        slots = [0 if i == 0 else (2 if i == L - 1 else 1) for i in range(L)]
        pkeys = [(2 * slots[i] + (1 if is_v_fn(w[i]) else 0)) for i in range(L)]
        # Real triphone counts (weighted)
        for t in range(L - 2):
            tri_idx.append((idxs[t], idxs[t + 1], idxs[t + 2]))
            tri_w.append(c)
        # Token-expanded positions for permutation
        pos_phone.extend(idxs * c)
        pos_pool.extend(pkeys * c)
        base = offset + np.arange(c, dtype=np.int32) * L
        for t in range(L - 2):
            t_p0.append(base + t)
            t_p1.append(base + t + 1)
            t_p2.append(base + t + 2)
        offset += c * L

    tri_idx = np.asarray(tri_idx, dtype=np.int32)
    tri_w = np.asarray(tri_w, dtype=np.float64)
    p0, p1, p2 = tri_idx[:, 0], tri_idx[:, 1], tri_idx[:, 2]

    pos_phone = np.asarray(pos_phone, dtype=np.int32)
    pos_pool = np.asarray(pos_pool, dtype=np.int8)
    pool_masks = [np.flatnonzero(pos_pool == k) for k in range(6)]
    t_p0 = np.concatenate(t_p0)
    t_p1 = np.concatenate(t_p1)
    t_p2 = np.concatenate(t_p2)

    edges, nmi_r = {}, {}
    for mname, D in D_dict.items():
        d1_r = D[p0, p1]
        d2_r = D[p1, p2]
        e1 = np.unique(np.quantile(d1_r, np.linspace(0, 1, 13)))
        e2 = np.unique(np.quantile(d2_r, np.linspace(0, 1, 13)))
        n1, n2 = len(e1) - 1, len(e2) - 1
        b1_r = np.clip(np.searchsorted(e1[1:-1], d1_r, side="right"), 0, n1 - 1)
        b2_r = np.clip(np.searchsorted(e2[1:-1], d2_r, side="right"), 0, n2 - 1)
        joint_r = np.zeros((n1, n2), dtype=np.float64)
        np.add.at(joint_r, (b1_r, b2_r), tri_w)
        nmi_r[mname] = nmi_from_joint(joint_r)
        edges[mname] = (e1, e2, n1, n2)

    shuf_nmis = {mname: [] for mname in D_dict}
    shuf_phones = np.empty_like(pos_phone)
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        for idx_arr in pool_masks:
            if len(idx_arr) > 0:
                vals = pos_phone[idx_arr].copy()
                rng.shuffle(vals)
                shuf_phones[idx_arr] = vals
        sp0 = shuf_phones[t_p0]
        sp1 = shuf_phones[t_p1]
        sp2 = shuf_phones[t_p2]
        for mname, D in D_dict.items():
            e1, e2, n1, n2 = edges[mname]
            d1_s = D[sp0, sp1]
            d2_s = D[sp1, sp2]
            b1_s = np.clip(np.searchsorted(e1[1:-1], d1_s, side="right"), 0, n1 - 1)
            b2_s = np.clip(np.searchsorted(e2[1:-1], d2_s, side="right"), 0, n2 - 1)
            joint_s = np.bincount(b1_s * n2 + b2_s, minlength=n1 * n2).reshape(n1, n2)
            shuf_nmis[mname].append(nmi_from_joint(joint_s))

    return {mname: float(nmi_r[mname] - np.mean(shuf_nmis[mname])) for mname in D_dict}


def main():
    os.makedirs("results", exist_ok=True)
    fdc = FeatureDistanceCache()
    feat_names = fdc.ft.names
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}
    lams = [0.01, 0.1, 1.0, 10.0]

    # Precompute sufficient statistics for fast exact NNLS
    stats_m, stats_i = {}, {}
    for c in codes:
        Xc = tables[c]["X"] - tables[c]["X"].mean(axis=0, keepdims=True)
        n = len(Xc)
        G = (Xc.T @ Xc) / n
        ym = tables[c]["d_mfcc_z"] - tables[c]["d_mfcc_z"].mean()
        yi = tables[c]["d_is_z"] - tables[c]["d_is_z"].mean()
        stats_m[c] = (G, (Xc.T @ ym) / n)
        stats_i[c] = (G, (Xc.T @ yi) / n)

    # 1. Nested CV for lambda
    print("=== 1. Nested CV for Lambda (17 outer folds x 16 inner folds) ===", flush=True)
    nested_m, nested_i, chosen_m, chosen_i = [], [], [], []
    for hold in codes:
        train_codes = [c for c in codes if c != hold]
        best_lm, best_rm = None, -1.0
        best_li, best_ri = None, -1.0
        for lam in lams:
            rm_in, ri_in = [], []
            for inner_hold in train_codes:
                in_tr = [c for c in train_codes if c != inner_hold]
                wm_in = fit_nnls_fast([stats_m[c][0] for c in in_tr], [stats_m[c][1] for c in in_tr], lam=lam)
                wi_in = fit_nnls_fast([stats_i[c][0] for c in in_tr], [stats_i[c][1] for c in in_tr], lam=lam)
                X_in = tables[inner_hold]["X"]
                rm_in.append(stats.spearmanr(X_in @ wm_in, tables[inner_hold]["d_mfcc"])[0])
                ri_in.append(stats.spearmanr(X_in @ wi_in, tables[inner_hold]["d_is"])[0])
            if np.mean(rm_in) > best_rm:
                best_rm, best_lm = float(np.mean(rm_in)), lam
            if np.mean(ri_in) > best_ri:
                best_ri, best_li = float(np.mean(ri_in)), lam
        chosen_m.append(best_lm)
        chosen_i.append(best_li)
        wm_out = fit_nnls_fast([stats_m[c][0] for c in train_codes], [stats_m[c][1] for c in train_codes], lam=best_lm)
        wi_out = fit_nnls_fast([stats_i[c][0] for c in train_codes], [stats_i[c][1] for c in train_codes], lam=best_li)
        X_te = tables[hold]["X"]
        nested_m.append(stats.spearmanr(X_te @ wm_out, tables[hold]["d_mfcc"])[0])
        nested_i.append(stats.spearmanr(X_te @ wi_out, tables[hold]["d_is"])[0])
    print(f"  Nested MFCC rho = {np.mean(nested_m):.4f} (chosen lambdas: {Counter(chosen_m)})", flush=True)
    print(f"  Nested IS   rho = {np.mean(nested_i):.4f} (chosen lambdas: {Counter(chosen_i)})", flush=True)

    # 2. VoxCommunis-only (14 languages, excluding MFA en/de/es)
    print("\n=== 2. VoxCommunis-Only (14 langs, excluding MFA en/de/es) ===")
    vxc_codes = [c for c in codes if c not in MFA_CODES]
    rm_vxc, rm_l1_vxc, ri_vxc, ri_l1_vxc = [], [], [], []
    for hold in vxc_codes:
        tr = [c for c in vxc_codes if c != hold]
        wm = fit_nnls_equal_lang([tables[c]["X"] for c in tr], [tables[c]["d_mfcc_z"] for c in tr], lam=0.1, center=True)
        wi = fit_nnls_equal_lang([tables[c]["X"] for c in tr], [tables[c]["d_is_z"] for c in tr], lam=0.1, center=True)
        X_te = tables[hold]["X"]
        rm_vxc.append(stats.spearmanr(X_te @ wm, tables[hold]["d_mfcc"])[0])
        rm_l1_vxc.append(stats.spearmanr(X_te.sum(axis=1), tables[hold]["d_mfcc"])[0])
        ri_vxc.append(stats.spearmanr(X_te @ wi, tables[hold]["d_is"])[0])
        ri_l1_vxc.append(stats.spearmanr(X_te.sum(axis=1), tables[hold]["d_is"])[0])
    wm_14 = fit_nnls_equal_lang([tables[c]["X"] for c in vxc_codes], [tables[c]["d_mfcc_z"] for c in vxc_codes], lam=0.1, center=True)
    wi_14 = fit_nnls_equal_lang([tables[c]["X"] for c in vxc_codes], [tables[c]["d_is_z"] for c in vxc_codes], lam=0.1, center=True)
    wm_17 = fit_nnls_equal_lang([tables[c]["X"] for c in codes], [tables[c]["d_mfcc_z"] for c in codes], lam=0.1, center=True)
    wi_17 = fit_nnls_equal_lang([tables[c]["X"] for c in codes], [tables[c]["d_is_z"] for c in codes], lam=0.1, center=True)
    print(f"  14-lang VXC MFCC: {np.mean(rm_vxc):.3f} vs L1 {np.mean(rm_l1_vxc):.3f} ({sum(a>b for a,b in zip(rm_vxc, rm_l1_vxc))}/14)")
    print(f"  14-lang VXC IS  : {np.mean(ri_vxc):.3f} vs L1 {np.mean(ri_l1_vxc):.3f} ({sum(a>b for a,b in zip(ri_vxc, ri_l1_vxc))}/14)")
    print(f"  Weight correlation (14-lang VXC vs 17-lang): MFCC r={stats.pearsonr(wm_14, wm_17)[0]:.4f}, IS r={stats.pearsonr(wi_14, wi_17)[0]:.4f}")

    # 3. Feature correlation, nonzero LOLO fold counts, and collinearity ablation
    print("\n=== 3. Feature Correlation & Nonzero LOLO Fold Proportions ===")
    X_all = np.vstack([tables[c]["X"] for c in codes])
    corr_mat = np.corrcoef(X_all, rowvar=False)
    corr_pairs = []
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            if not np.isnan(corr_mat[i, j]) and abs(corr_mat[i, j]) >= 0.40:
                corr_pairs.append((abs(corr_mat[i, j]), corr_mat[i, j], feat_names[i], feat_names[j]))
    corr_pairs.sort(reverse=True)
    print("  Top correlated PanPhon feature pairs (|r| >= 0.40):")
    for _, r, f1, f2 in corr_pairs[:12]:
        print(f"    {f1:8s} - {f2:8s}: r = {r:+.3f}")

    wm_folds = np.array([fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != h], [tables[c]["d_mfcc_z"] for c in codes if c != h], lam=0.1, center=True) for h in codes])
    wi_folds = np.array([fit_nnls_equal_lang([tables[c]["X"] for c in codes if c != h], [tables[c]["d_is_z"] for c in codes if c != h], lam=0.1, center=True) for h in codes])
    fold_df = pd.DataFrame({
        "feature": feat_names,
        "w_mfcc": wm_17,
        "nz_folds_mfcc": (wm_folds > 1e-4).sum(axis=0),
        "w_is": wi_17,
        "nz_folds_is": (wi_folds > 1e-4).sum(axis=0),
    })
    fold_df.to_csv("results/paperA_rev03_feat_folds.csv", index=False)
    print("  Features with non-17/17 and non-0/17 fold counts:")
    print(fold_df[((fold_df["nz_folds_mfcc"] > 0) & (fold_df["nz_folds_mfcc"] < 17)) | ((fold_df["nz_folds_is"] > 0) & (fold_df["nz_folds_is"] < 17))].to_string(index=False))

    # Collinearity ablation: drop the highest-correlated redundant features (syl, cons, cont, cor)
    drop_idx = [feat_names.index(f) for f in ("syl", "cons", "cont", "cor")]
    keep_idx = [i for i in range(len(feat_names)) if i not in drop_idx]
    rm_abl, ri_abl = [], []
    for hold in codes:
        wm_a = fit_nnls_equal_lang([tables[c]["X"][:, keep_idx] for c in codes if c != hold], [tables[c]["d_mfcc_z"] for c in codes if c != hold], lam=0.1, center=True)
        wi_a = fit_nnls_equal_lang([tables[c]["X"][:, keep_idx] for c in codes if c != hold], [tables[c]["d_is_z"] for c in codes if c != hold], lam=0.1, center=True)
        X_te = tables[hold]["X"][:, keep_idx]
        rm_abl.append(stats.spearmanr(X_te @ wm_a, tables[hold]["d_mfcc"])[0])
        ri_abl.append(stats.spearmanr(X_te @ wi_a, tables[hold]["d_is"])[0])
    print(f"  Collinearity ablation (dropping syl, cons, cont, cor): MFCC rho={np.mean(rm_abl):.4f}, IS rho={np.mean(ri_abl):.4f}")

    # 4. Class-specific weights (C-C, V-V, V-C)
    print("\n=== 4. Class-Specific LOLO Weights (C-C, V-V, V-C) ===")
    for cls_name, mask_fn in [
        ("C-C", lambda is_v, i, j: (~is_v[i]) & (~is_v[j])),
        ("V-V", lambda is_v, i, j: is_v[i] & is_v[j]),
        ("V-C", lambda is_v, i, j: is_v[i] != is_v[j]),
    ]:
        cls_X, cls_ym, cls_yi, cls_raw_m, cls_raw_i = {}, {}, {}, {}, {}
        for c in codes:
            vecs = data[f"{c}_panphon"].astype(np.float64)
            is_v = (vecs[:, 0] == 1)
            ti, tj = np.triu_indices(len(vecs), k=1)
            m = mask_fn(is_v, ti, tj)
            Xc = tables[c]["X"][m]
            ym_raw = tables[c]["d_mfcc"][m]
            yi_raw = tables[c]["d_is"][m]
            cls_X[c] = Xc
            cls_raw_m[c] = ym_raw
            cls_raw_i[c] = yi_raw
            cls_ym[c] = (ym_raw - ym_raw.mean()) / (ym_raw.std() + 1e-12)
            yi_log = np.log1p(yi_raw)
            cls_yi[c] = (yi_log - yi_log.mean()) / (yi_log.std() + 1e-12)
        rm_cls, rm_l1, ri_cls, ri_l1 = [], [], [], []
        for hold in codes:
            wm_c = fit_nnls_equal_lang([cls_X[c] for c in codes if c != hold], [cls_ym[c] for c in codes if c != hold], lam=0.1, center=True)
            wi_c = fit_nnls_equal_lang([cls_X[c] for c in codes if c != hold], [cls_yi[c] for c in codes if c != hold], lam=0.1, center=True)
            rm_cls.append(stats.spearmanr(cls_X[hold] @ wm_c, cls_raw_m[hold])[0])
            rm_l1.append(stats.spearmanr(cls_X[hold].sum(axis=1), cls_raw_m[hold])[0])
            ri_cls.append(stats.spearmanr(cls_X[hold] @ wi_c, cls_raw_i[hold])[0])
            ri_l1.append(stats.spearmanr(cls_X[hold].sum(axis=1), cls_raw_i[hold])[0])
        print(f"  {cls_name}: MFCC class-specific={np.mean(rm_cls):.3f} vs L1={np.mean(rm_l1):.3f} ({sum(a>b for a,b in zip(rm_cls, rm_l1))}/17) | "
              f"IS class-specific={np.mean(ri_cls):.3f} vs L1={np.mean(ri_l1):.3f} ({sum(a>b for a,b in zip(ri_cls, ri_l1))}/17)")

    # 5. MDS Negative-Eigenvalue & 2D Variance Diagnostics
    print("\n=== 5. MDS Negative Eigenvalue Magnitude & 2D Variance ===")
    mds_rows = []
    for c in codes:
        vecs = data[f"{c}_panphon"].astype(np.float64)
        mu = data[f"{c}_lda_mu"].astype(np.float64)
        spec = data[f"{c}_mel_spec"].astype(np.float64)
        n = len(vecs)
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        D_is = 0.5 * (np.mean(ratio - np.log(ratio) - 1.0, axis=2) + np.mean(ratio - np.log(ratio) - 1.0, axis=2).T)
        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = (diff > 0).sum(axis=2).astype(np.float64)
        D_l1 = diff.sum(axis=2)
        wm = fit_nnls_equal_lang([tables[x]["X"] for x in codes if x != c], [tables[x]["d_mfcc_z"] for x in codes if x != c], lam=0.1, center=True)
        D_wm = diff @ wm
        for mname, D in [("LDA-MFCC", D_mfcc), ("IS", D_is), ("Hamming", D_ham), ("L1", D_l1), ("d_w(MFCC)", D_wm)]:
            nf, pf = eval_mds_eigen(D)
            mds_rows.append({"code": c, "metric": mname, "neg_frac": nf, "pos2d_frac": pf})
    mds_df = pd.DataFrame(mds_rows)
    mds_df.to_csv("results/paperA_rev03_mds_diag.csv", index=False)
    print(mds_df.groupby("metric")[["neg_frac", "pos2d_frac"]].mean().round(3).to_string())

    # 6. Bootstrap CIs for rho(seq_mi_excess, w_mfcc / w_is)
    print("\n=== 6. Bootstrap CIs for Feature-Profile Correlations (24 features) ===")
    fprof = pd.read_csv("results/paperA_rev_feat_seq_profile.csv")
    rng = np.random.default_rng(42)
    bm, bi = [], []
    for _ in range(10000):
        idx = rng.integers(0, len(fprof), size=len(fprof))
        bm.append(stats.spearmanr(fprof["seq_mi_excess"].iloc[idx], fprof["w_mfcc"].iloc[idx])[0])
        bi.append(stats.spearmanr(fprof["seq_mi_excess"].iloc[idx], fprof["w_is"].iloc[idx])[0])
    print(f"  rho(DeltaMI, w_MFCC) = {stats.spearmanr(fprof['seq_mi_excess'], fprof['w_mfcc'])[0]:.3f} [95% CI: {np.nanpercentile(bm, 2.5):.3f}, {np.nanpercentile(bm, 97.5):.3f}]")
    print(f"  rho(DeltaMI, w_IS)   = {stats.spearmanr(fprof['seq_mi_excess'], fprof['w_is'])[0]:.3f} [95% CI: {np.nanpercentile(bi, 2.5):.3f}, {np.nanpercentile(bi, 97.5):.3f}]")

    # 7. Coverage diagnostics & Position-Aware C/V Shuffle + 100-seed MC
    print("\n=== 7. Token Coverage, Excluded Phones, & Position-Aware C/V Shuffle (100 seeds) ===")
    cov_rows, pos_rows = [], []
    for code, name, family, mode in LANGUAGES:
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)
        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_ham = (diff > 0).sum(axis=2).astype(np.float64)
        D_l1 = diff.sum(axis=2)
        wm = fit_nnls_equal_lang([tables[x]["X"] for x in codes if x != code], [tables[x]["d_mfcc_z"] for x in codes if x != code], lam=0.1, center=True)
        wi = fit_nnls_equal_lang([tables[x]["X"] for x in codes if x != code], [tables[x]["d_is_z"] for x in codes if x != code], lam=0.1, center=True)
        D_wm = diff @ wm
        D_wi = diff @ wi
        D_mfcc = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        transcribe = build_transcriber(mode, fdc)
        raw_counts = load_ud_word_counts(os.path.join("data", "ud", f"{code}.conllu"))
        word_counts = {}
        for word, cnt in raw_counts.items():
            seg = tuple(transcribe(word))
            if seg:
                word_counts[seg] = word_counts.get(seg, 0) + cnt
        ge3 = {w: c for w, c in word_counts.items() if len(w) >= 3}
        tot_tok = sum(ge3.values())
        excl_counts = Counter()
        kept_tok = 0
        for w, c in ge3.items():
            missing = [p for p in w if p not in ac_to_i]
            if not missing:
                kept_tok += c
            else:
                for p in set(missing):
                    excl_counts[p] += c
        top_excl = ", ".join(f"{p}({n})" for p, n in excl_counts.most_common(4))
        cov_rows.append({
            "code": code, "language": name, "tot_tok": tot_tok, "kept_tok": kept_tok,
            "excl_tok": tot_tok - kept_tok, "cov_pct": 100.0 * kept_tok / tot_tok,
            "top_excluded": top_excl,
        })

        is_v_fn = lambda p: bool(vecs[ac_to_i[p], 0] == 1)
        res_m = eval_12bin_nmi_multi(
            word_counts, ac_to_i,
            {"pos_ham": D_ham, "pos_l1": D_l1, "pos_wm": D_wm, "pos_wi": D_wi, "pos_dm": D_mfcc, "pos_di": D_is},
            is_v_fn, n_seeds=100,
        )
        res_m["code"] = code
        pos_rows.append(res_m)

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv("results/paperA_rev03_coverage.csv", index=False)
    print(cov_df[["code", "cov_pct", "excl_tok", "top_excluded"]].to_string(index=False))

    pos_df = pd.DataFrame(pos_rows)
    pos_df.to_csv("results/paperA_rev03_seq_pos.csv", index=False)
    print("\n  [Position-Aware C/V Shuffle (100 seeds) 12-bin Delta NMI]")
    for col in ["pos_ham", "pos_l1", "pos_dm", "pos_di", "pos_wm", "pos_wi"]:
        vals = pos_df[col]
        w_s, p_v = two_sided_wilcoxon(vals)
        ci = bootstrap_ci(vals)
        print(f"    {col:8s}: mean={vals.mean():.4f} [{ci[0]:.4f}, {ci[1]:.4f}], >0: {(vals>0).sum()}/17, p={p_v:.2e}")


if __name__ == "__main__":
    main()

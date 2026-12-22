#!/usr/bin/env python3
"""Review02 verification experiments:
1) Cepstral un-liftering (L_cep = 22) sensitivity check for IDCT Mel envelopes & IS divergence.
2) Leave-One-Family-Out (LOFO) cross-validation across all 9 language families.
3) 100-seed C/V-template-preserving quantile NMI (same reference quantile edges) + seed SD."""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import idct

from analyze_crosslinguistic import (
    LANGUAGES,
    FeatureDistanceCache,
    build_transcriber,
    load_ud_word_counts,
)
from pilot_acoustic_weights import compute_pair_tables
from pilot_perceptual_nmi_check import compute_mi_nmi, make_cv_shuffled_words
from run_paperA_revisions import fit_nnls_equal_lang


def main():
    fdc = FeatureDistanceCache()
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}
    broad_fam = {c: ("Indo-European" if f.startswith("Indo-European") else f) for c, _, f, _ in LANGUAGES}
    families = sorted(set(broad_fam.values()))
    rng = np.random.default_rng(42)

    # 1. Leave-One-Family-Out (LOFO) Cross-Validation across 9 families
    print("=== 1. Leave-One-Family-Out (LOFO) Cross-Validation (9 families, 17 languages) ===")
    lofo_rows = []
    for code in codes:
        fam = broad_fam[code]
        train_codes = [c for c in codes if broad_fam[c] != fam]
        wm = fit_nnls_equal_lang([tables[c]["X"] for c in train_codes],
                                 [tables[c]["d_mfcc_z"] for c in train_codes], lam=0.1, center=True)
        wi = fit_nnls_equal_lang([tables[c]["X"] for c in train_codes],
                                 [tables[c]["d_is_z"] for c in train_codes], lam=0.1, center=True)
        X_te = tables[code]["X"]
        d_l1 = X_te.sum(axis=1)
        rho_m_l1 = float(stats.spearmanr(d_l1, tables[code]["d_mfcc"])[0])
        rho_m_w = float(stats.spearmanr(X_te @ wm, tables[code]["d_mfcc"])[0])
        rho_i_l1 = float(stats.spearmanr(d_l1, tables[code]["d_is"])[0])
        rho_i_w = float(stats.spearmanr(X_te @ wi, tables[code]["d_is"])[0])
        lofo_rows.append({
            "code": code, "family": fam,
            "mfcc_l1": rho_m_l1, "mfcc_lofo": rho_m_w,
            "is_l1": rho_i_l1, "is_lofo": rho_i_w,
        })
    df_lofo = pd.DataFrame(lofo_rows)
    w_m, p_m = stats.wilcoxon(df_lofo["mfcc_lofo"], df_lofo["mfcc_l1"], alternative="two-sided")
    w_i, p_i = stats.wilcoxon(df_lofo["is_lofo"], df_lofo["is_l1"], alternative="two-sided")
    print(f"  LOFO MFCC: L1={df_lofo['mfcc_l1'].mean():.3f} -> LOFO-w={df_lofo['mfcc_lofo'].mean():.3f} "
          f"({(df_lofo['mfcc_lofo']>df_lofo['mfcc_l1']).sum()}/17, W={w_m:.1f}, two-sided p={p_m:.2e})")
    print(f"  LOFO IS  : L1={df_lofo['is_l1'].mean():.3f} -> LOFO-w={df_lofo['is_lofo'].mean():.3f} "
          f"({(df_lofo['is_lofo']>df_lofo['is_l1']).sum()}/17, W={w_i:.1f}, two-sided p={p_i:.2e})")

    # 2. Check Kaldi cepstral liftering (L_cep = 22) effect on IDCT Mel envelopes:
    # Note: in all17_phone_acoustics.npz we saved mel_spec = exp(idct(c_liftered)).
    # Taking dct(log(mel_spec)) recovers c_liftered exactly, then dividing by lifter = 1 + 11*sin(pi*k/22) gives un-liftered c_raw!
    from scipy.fft import dct
    k_idx = np.arange(13, dtype=np.float64)
    lifter = 1.0 + (22.0 / 2.0) * np.sin(np.pi * k_idx / 22.0)
    is_corrs = []
    for code in codes:
        spec = data[f"{code}_mel_spec"].astype(np.float64)
        log_spec = np.log(spec)
        c_lif = dct(log_spec, type=2, norm="ortho", axis=1)[:, :13]
        c_unlif = c_lif / lifter[None, :]
        spec_unlif = np.exp(idct(c_unlif, type=2, n=23, norm="ortho", axis=1))

        n = len(spec)
        tri = np.triu_indices(n, k=1)
        r1 = spec[:, None, :] / spec[None, :, :]
        d1 = np.log1p(0.5 * (np.mean(r1 - np.log(r1) - 1.0, axis=2) + np.mean(r1 - np.log(r1) - 1.0, axis=2).T))[tri]
        r2 = spec_unlif[:, None, :] / spec_unlif[None, :, :]
        d2 = np.log1p(0.5 * (np.mean(r2 - np.log(r2) - 1.0, axis=2) + np.mean(r2 - np.log(r2) - 1.0, axis=2).T))[tri]
        is_corrs.append(float(stats.spearmanr(d1, d2)[0]))
    print(f"\n=== 2. Liftered vs Un-liftered (L_cep=22) IS Divergence Correlation ===")
    print(f"  Mean Spearman rho across 17 languages = {np.mean(is_corrs):.3f} (min={np.min(is_corrs):.3f}, max={np.max(is_corrs):.3f})")

    # 3. 100-seed C/V-template-preserving quantile NMI (same reference edges)
    print("\n=== 3. 100-Seed Quantile 12-bin Delta NMI & Shuffled SD ===")
    w_is_univ = fit_nnls_equal_lang([tables[c]["X"] for c in codes], [tables[c]["d_is_z"] for c in codes], lam=0.1, center=True)
    dnmi_100 = {m: [] for m in ["l1", "dir_is", "w_is"]}
    sd_100 = {m: [] for m in ["l1", "dir_is", "w_is"]}

    for code, name, family, mode in LANGUAGES:
        ac_phones = list(data[f"{code}_phones"])
        ac_to_i = {p: i for i, p in enumerate(ac_phones)}
        vecs = data[f"{code}_panphon"].astype(np.float64)
        spec = data[f"{code}_mel_spec"].astype(np.float64)
        is_vowel = np.array([vecs[i, 0] == 1 for i in range(len(ac_phones))], dtype=bool)
        diff = np.abs(vecs[:, None, :] - vecs[None, :, :])
        D_l1 = diff.sum(axis=2)
        D_wis = np.tensordot(diff, w_is_univ, axes=([2], [0]))
        ratio = spec[:, None, :] / spec[None, :, :]
        is_mat = np.mean(ratio - np.log(ratio) - 1.0, axis=2)
        D_is = np.log1p(0.5 * (is_mat + is_mat.T))

        path = os.path.join("data", "ud", f"{code}.conllu")
        word_counts = load_ud_word_counts(path)
        transcribe = build_transcriber(mode, fdc)
        word_idx_counts = []
        for word, count in word_counts.items():
            segs = transcribe(word)
            if len(segs) >= 3 and all(s in ac_to_i for s in segs):
                word_idx_counts.append(([ac_to_i[s] for s in segs], count))

        cv_lists = [make_cv_shuffled_words(word_idx_counts, is_vowel, rng) for _ in range(100)]
        tri = np.triu_indices(len(ac_phones), k=1)

        for mname, D_raw in [("l1", D_l1), ("dir_is", D_is), ("w_is", D_wis)]:
            edges = np.quantile(D_raw[tri], np.linspace(0, 1, 13))
            dm = np.searchsorted(edges[1:-1], D_raw, side="right").astype(np.int32)
            _, nr = compute_mi_nmi(word_idx_counts, dm)
            ncs = [compute_mi_nmi(cw, dm)[1] for cw in cv_lists]
            dnmi_100[mname].append(nr - float(np.mean(ncs)))
            sd_100[mname].append(float(np.std(ncs)))

    for mname in ["l1", "dir_is", "w_is"]:
        vals = np.array(dnmi_100[mname])
        sds = np.array(sd_100[mname])
        w_s, p_v = stats.wilcoxon(vals, alternative="two-sided")
        print(f"  {mname:6s}: mean dNMI={vals.mean():.4f}, mean null SD={sds.mean():.5f}, >0: {(vals>0).sum()}/17, W={w_s:.1f}, p={p_v:.2e}")


if __name__ == "__main__":
    main()

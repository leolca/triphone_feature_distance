#!/usr/bin/env python3
"""Export OLO-ordered normalized phone-pair distance matrices for 8 additional
family representatives (en, fi, tr, id, ta, mt, vi, yo) for Appendix B."""

import os
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

from analyze_crosslinguistic import LANGUAGES
from pilot_acoustic_weights import compute_pair_tables
from run_paperA_revisions import fit_nnls_equal_lang

REPS = ["en", "fi", "tr", "id", "ta", "mt", "vi", "yo"]


def main():
    os.makedirs("results", exist_ok=True)
    data = np.load("results/all17_phone_acoustics.npz", allow_pickle=False)
    tables = compute_pair_tables(data)
    codes = [c for c, _, _, _ in LANGUAGES]
    lang_info = {c: (n, f, m) for c, n, f, m in LANGUAGES}

    rows = []
    for code in REPS:
        name, family, _ = lang_info[code]
        fam_short = "Indo-European" if family.startswith("Indo-European") else family
        phones = list(data[f"{code}_phones"])
        vecs = data[f"{code}_panphon"].astype(np.float64)
        mu = data[f"{code}_lda_mu"].astype(np.float64)
        w_lolo = fit_nnls_equal_lang(
            [tables[c]["X"] for c in codes if c != code],
            [tables[c]["d_mfcc_z"] for c in codes if c != code],
            lam=0.1,
            center=True,
        )

        D_mfcc_raw = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        Z = linkage(squareform(D_mfcc_raw, checks=False), method="average")
        order = list(leaves_list(optimal_leaf_ordering(Z, squareform(D_mfcc_raw, checks=False))))

        vecs_ord = vecs[order]
        mu_ord = mu[order]
        diff = np.abs(vecs_ord[:, None, :] - vecs_ord[None, :, :])
        D_ham = (diff > 0).sum(axis=2).astype(np.float64)
        D_dw = np.tensordot(diff, w_lolo, axes=([2], [0]))
        D_mfcc = np.linalg.norm(mu_ord[:, None, :] - mu_ord[None, :, :], axis=2)

        label = f"{name} ({code}, {fam_short})"
        n = len(order)
        for mname, D in [("A. Acoustic LDA-MFCC", D_mfcc), ("B. LOLO Weighted (d_w)", D_dw), ("C. Unweighted Hamming", D_ham)]:
            Dn = D / (D.max() + 1e-12)
            for i in range(n):
                for j in range(n):
                    rows.append({
                        "code": code,
                        "lang_label": label,
                        "metric": mname,
                        "i": (i + 0.5) / n,
                        "j": (j + 0.5) / n,
                        "dist": float(Dn[i, j]),
                    })

    pd.DataFrame(rows).to_csv("results/paperA_hm_families.csv", index=False)
    print("Exported 8 family representative matrices cleanly!")


if __name__ == "__main__":
    main()

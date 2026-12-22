#!/usr/bin/env python3
"""Download VoxCommunis Kaldi GMM-HMM acoustic models for 14 languages (into /tmp),
extract per-phone LDA-MFCC centroids and reconstructed Mel-spectral envelopes,
and save compact representations to results/vxc_phone_acoustics.npz."""

import json
import os
import struct
import urllib.request
import zipfile
import numpy as np
from scipy.fft import idct

from analyze_crosslinguistic import FeatureDistanceCache

VXC_MODELS = {
    "fi": "fi_vxc_acoustic27.zip",
    "fr": "fr_vxc_acoustic27.zip",
    "hi": "hi_epi_acoustic17.zip",
    "hu": "hu_xpf_acoustic27.zip",
    "id": "id_epi_acoustic17.zip",
    "ko": "ko_vxc_acoustic20.zip",
    "mt": "mt_epi_acoustic27.zip",
    "pl": "pl_epi_acoustic27.zip",
    "pt": "pt_vxc_acoustic27.zip",
    "ru": "ru_epi_acoustic27.zip",
    "ta": "ta_epi_acoustic17.zip",
    "tr": "tr_xpf_acoustic17.zip",
    "vi": "vi_epi_acoustic27.zip",
    "yo": "yo_vxc_acoustic27.zip",
}

BASE_URL = "https://huggingface.co/datasets/pacscilab/VoxCommunis/resolve/main/acoustic_models/"


def read_kaldi_vec(buf, pos):
    assert buf[pos:pos + 4] == b"FV \x04", f"Bad vec header at {pos}: {buf[pos:pos + 10]}"
    pos += 4
    n = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    arr = np.frombuffer(buf, dtype=np.float32, count=n, offset=pos).copy()
    return arr, pos + 4 * n


def read_kaldi_mat(buf, pos):
    assert buf[pos:pos + 4] == b"FM \x04", f"Bad mat header at {pos}: {buf[pos:pos + 10]}"
    pos += 4
    rows = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    assert buf[pos:pos + 1] == b"\x04"
    pos += 1
    cols = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    arr = np.frombuffer(buf, dtype=np.float32, count=rows * cols, offset=pos).copy().reshape(rows, cols)
    return arr, pos + 4 * rows * cols


def parse_zip_acoustics(zip_path: str, fdc: FeatureDistanceCache):
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        def find_member(suffix):
            for nm in names:
                if nm.endswith("/" + suffix) or nm == suffix:
                    return nm
            return None

        meta = json.loads(zf.read(find_member("meta.json")))
        lda_bytes = zf.read(find_member("lda.mat"))
        mdl_bytes = zf.read(find_member("final.mdl"))
        pdf_counts = json.loads(zf.read(find_member("phone_pdf.counts")))

    feats_cfg = meta.get("features", {})
    n_mfcc = int(feats_cfg.get("num_coefficients", 13))
    n_mel = int(feats_cfg.get("num_mel_bins", 23))
    left_ctx = int(feats_cfg.get("splice_left_context", 3))

    lda_mat, _ = read_kaldi_mat(lda_bytes, 2)
    pinv_lda = np.linalg.pinv(lda_mat)

    pdf_means = []
    pos = 0
    while True:
        idx = mdl_bytes.find(b"<DiagGMM>", pos)
        if idx == -1:
            break
        p = mdl_bytes.find(b"<WEIGHTS> ", idx) + len(b"<WEIGHTS> ")
        w, p = read_kaldi_vec(mdl_bytes, p)
        p = mdl_bytes.find(b"<MEANS_INVVARS> ", p) + len(b"<MEANS_INVVARS> ")
        m_iv, p = read_kaldi_mat(mdl_bytes, p)
        p = mdl_bytes.find(b"<INV_VARS> ", p) + len(b"<INV_VARS> ")
        iv, p = read_kaldi_mat(mdl_bytes, p)
        means = m_iv / iv
        pdf_means.append((w[:, None] * means).sum(axis=0))
        pos = p

    phones = []
    lda_mus = []
    mel_specs = []
    panphon_vecs = []

    for ph, cnts in pdf_counts.items():
        if ph in ("sil", "spn", "<eps>"):
            continue
        vec = fdc.seg_to_vec(ph)
        if vec is None:
            continue
        tot = sum(cnts.values())
        if tot == 0:
            continue
        mu = np.zeros_like(pdf_means[0])
        for pid_str, c in cnts.items():
            mu += (c / tot) * pdf_means[int(pid_str)]
        spliced = mu @ pinv_lda.T
        center_mfcc = spliced[left_ctx * n_mfcc : (left_ctx + 1) * n_mfcc]
        log_mel = idct(center_mfcc, type=2, n=n_mel, norm="ortho")
        mel_spec = np.exp(log_mel)

        phones.append(ph)
        lda_mus.append(mu)
        mel_specs.append(mel_spec)
        panphon_vecs.append(vec)

    return {
        "phones": np.array(phones),
        "lda_mu": np.array(lda_mus, dtype=np.float32),
        "mel_spec": np.array(mel_specs, dtype=np.float32),
        "panphon": np.array(panphon_vecs, dtype=np.int8),
        "n_pdfs": len(pdf_means),
    }


def main():
    os.makedirs("/tmp/vxc_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    fdc = FeatureDistanceCache()

    save_dict = {}
    for code, fname in VXC_MODELS.items():
        # Reuse /tmp/ko_vxc_acoustic20.zip if already present
        local_path = f"/tmp/{fname}" if os.path.exists(f"/tmp/{fname}") else f"/tmp/vxc_models/{fname}"
        if not os.path.exists(local_path):
            url = BASE_URL + fname
            print(f"[{code}] Downloading {fname}...", flush=True)
            urllib.request.urlretrieve(url, local_path)
        else:
            print(f"[{code}] Using cached {local_path}", flush=True)

        res = parse_zip_acoustics(local_path, fdc)
        print(f"  -> {len(res['phones'])} IPA phones matched, {res['n_pdfs']} PDFs", flush=True)
        for k in ("phones", "lda_mu", "mel_spec", "panphon"):
            save_dict[f"{code}_{k}"] = res[k]

        # Clean up downloaded zip in /tmp/vxc_models to save space
        if local_path.startswith("/tmp/vxc_models/"):
            os.remove(local_path)

    out_path = "results/vxc_phone_acoustics.npz"
    np.savez_compressed(out_path, **save_dict)
    print(f"Saved all 14 languages to {out_path}")


if __name__ == "__main__":
    main()

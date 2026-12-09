#!/usr/bin/env python3
"""Download and preprocess real multimodal datasets for mvm v0.2 into data/*.pt caches."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.io import wavfile
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mvm.blueprints import featurize_texts_hashed256

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FASHION_NAMES = [
    "t-shirt",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
]
DIGIT_WORD_NAMES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
]
AG_NEWS_NAMES = ["world news", "sports", "business", "science and technology"]
EMOTION_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def log(msg: str) -> None:
    print(msg, flush=True)


def prepare_cifar100() -> None:
    out_p = DATA_DIR / "cifar100_fast.pt"
    if out_p.is_file():
        log(f"[skip] {out_p} exists")
        return
    t0 = time.time()
    p_tr = hf_hub_download("uoft-cs/cifar100", "cifar100/train-00000-of-00001.parquet", repo_type="dataset")
    p_te = hf_hub_download("uoft-cs/cifar100", "cifar100/test-00000-of-00001.parquet", repo_type="dataset")

    t_te = pq.read_table(p_te)
    hf_meta = json.loads(t_te.schema.metadata[b"huggingface"].decode())
    fine_names = [s.replace("_", " ") for s in hf_meta["info"]["features"]["fine_label"]["names"]]
    coarse_names = [s.replace("_", " ") for s in hf_meta["info"]["features"]["coarse_label"]["names"]]

    def parse_split(tab: pq.Table) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        imgs = []
        for item in tab.column("img").to_pylist():
            b = item["bytes"] if isinstance(item, dict) else item
            imgs.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8))
        y_fine = torch.tensor(tab.column("fine_label").to_pylist(), dtype=torch.long)
        y_coarse = torch.tensor(tab.column("coarse_label").to_pylist(), dtype=torch.long)
        return torch.from_numpy(np.stack(imgs)), y_fine, y_coarse

    x_tr, yf_tr, yc_tr = parse_split(pq.read_table(p_tr))
    x_te, yf_te, yc_te = parse_split(t_te)
    torch.save(
        {
            "x_train": x_tr,
            "y_fine_train": yf_tr,
            "y_coarse_train": yc_tr,
            "x_test": x_te,
            "y_fine_test": yf_te,
            "y_coarse_test": yc_te,
            "fine_names": fine_names,
            "coarse_names": coarse_names,
        },
        out_p,
    )
    log(f"[CIFAR-100] Saved {out_p} in {time.time() - t0:.1f}s | train={x_tr.shape}")


def prepare_fashion_mnist() -> None:
    out_p = DATA_DIR / "fashion_mnist_fast.pt"
    if out_p.is_file():
        log(f"[skip] {out_p} exists")
        return
    t0 = time.time()
    p_tr = hf_hub_download("zalando-datasets/fashion_mnist", "fashion_mnist/train-00000-of-00001.parquet", repo_type="dataset")
    p_te = hf_hub_download("zalando-datasets/fashion_mnist", "fashion_mnist/test-00000-of-00001.parquet", repo_type="dataset")

    def parse_split(tab: pq.Table) -> tuple[torch.Tensor, torch.Tensor]:
        imgs = []
        for item in tab.column("image").to_pylist():
            b = item["bytes"] if isinstance(item, dict) else item
            im = Image.open(io.BytesIO(b)).convert("L").resize((32, 32), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
            imgs.append(np.stack([arr, arr, arr], axis=-1))
        y = torch.tensor(tab.column("label").to_pylist(), dtype=torch.long)
        return torch.from_numpy(np.stack(imgs)), y

    x_tr, y_tr = parse_split(pq.read_table(p_tr))
    x_te, y_te = parse_split(pq.read_table(p_te))
    torch.save(
        {
            "x_train": x_tr,
            "y_train": y_tr,
            "x_test": x_te,
            "y_test": y_te,
            "class_names": FASHION_NAMES,
        },
        out_p,
    )
    log(f"[Fashion-MNIST] Saved {out_p} in {time.time() - t0:.1f}s | train={x_tr.shape}")


def wav_bytes_to_logmel_32x64(wav_bytes: bytes, target_sr: int = 16000) -> torch.Tensor:
    sr, pcm = wavfile.read(io.BytesIO(wav_bytes))
    wav = torch.from_numpy(np.asarray(pcm, dtype=np.float32))
    if wav.ndim > 1:
        wav = wav.mean(dim=-1)
    max_abs = float(wav.abs().max().item())
    if max_abs > 0:
        wav = wav / max_abs
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, target_sr).squeeze(0)

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=512,
        hop_length=max(len(wav) // 64, 64),
        n_mels=32,
        power=2.0,
    )
    spec = torch.log(mel_tf(wav.unsqueeze(0)).clamp(min=1e-6))  # [1, 32, T]
    spec = F.interpolate(spec.unsqueeze(0), size=(32, 64), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    spec = (spec - spec.mean()) / (spec.std() + 1e-5)
    return spec


def prepare_real_audio() -> None:
    out_p = DATA_DIR / "audio_real_fast.pt"
    if out_p.is_file():
        log(f"[skip] {out_p} exists")
        return
    t0 = time.time()

    # 1. Free Spoken Digit Dataset (2700 train, 300 test, real human voices 0-9)
    p_f_tr = hf_hub_download("mteb/free-spoken-digit-dataset", "data/train-00000-of-00001.parquet", repo_type="dataset")
    p_f_te = hf_hub_download("mteb/free-spoken-digit-dataset", "data/test-00000-of-00001.parquet", repo_type="dataset")

    def parse_fsdd(p: str) -> tuple[torch.Tensor, torch.Tensor]:
        tab = pq.read_table(p)
        specs = [wav_bytes_to_logmel_32x64(a["bytes"]) for a in tab.column("audio").to_pylist()]
        lbls = torch.tensor(tab.column("label").to_pylist(), dtype=torch.long)
        return torch.stack(specs), lbls

    fsdd_x_tr, fsdd_y_tr = parse_fsdd(p_f_tr)
    fsdd_x_te, fsdd_y_te = parse_fsdd(p_f_te)

    # 2. ESC-50 Real Environmental Audio (2000 5-second clips across 50 classes; fold 1-4 train, fold 5 test)
    p_e1 = hf_hub_download("ashraq/esc50", "data/train-00000-of-00002-2f1ab7b824ec751f.parquet", repo_type="dataset")
    p_e2 = hf_hub_download("ashraq/esc50", "data/train-00001-of-00002-27425e5c1846b494.parquet", repo_type="dataset")

    esc_tr_x, esc_tr_y, esc_te_x, esc_te_y = [], [], [], []
    cat_by_target: dict[int, str] = {}
    for p_e in (p_e1, p_e2):
        tab = pq.read_table(p_e)
        for row in tab.to_pylist():
            tgt = int(row["target"])
            cat_by_target[tgt] = str(row["category"]).replace("_", " ")
            spec = wav_bytes_to_logmel_32x64(row["audio"]["bytes"])
            if int(row["fold"]) == 5:
                esc_te_x.append(spec)
                esc_te_y.append(tgt)
            else:
                esc_tr_x.append(spec)
                esc_tr_y.append(tgt)

    esc_names = [cat_by_target[i] for i in range(50)]
    torch.save(
        {
            "fsdd": {
                "x_train": fsdd_x_tr,
                "y_train": fsdd_y_tr,
                "x_test": fsdd_x_te,
                "y_test": fsdd_y_te,
                "class_names": [f"spoken digit {w}" for w in DIGIT_WORD_NAMES],
                "short_names": DIGIT_WORD_NAMES,
            },
            "esc50": {
                "x_train": torch.stack(esc_tr_x),
                "y_train": torch.tensor(esc_tr_y, dtype=torch.long),
                "x_test": torch.stack(esc_te_x),
                "y_test": torch.tensor(esc_te_y, dtype=torch.long),
                "class_names": esc_names,
            },
        },
        out_p,
    )
    log(
        f"[Real Audio] Saved {out_p} in {time.time() - t0:.1f}s | fsdd_train={fsdd_x_tr.shape}, esc50_train={len(esc_tr_x)}"
    )


def prepare_real_text() -> None:
    out_p = DATA_DIR / "text_real_fast.pt"
    if out_p.is_file():
        log(f"[skip] {out_p} exists")
        return
    t0 = time.time()

    # 1. AG News (sample balanced 24,000 train + full 7,600 test)
    p_ag_tr = hf_hub_download("fancyzhx/ag_news", "data/train-00000-of-00001.parquet", repo_type="dataset")
    p_ag_te = hf_hub_download("fancyzhx/ag_news", "data/test-00000-of-00001.parquet", repo_type="dataset")

    tab_ag_tr = pq.read_table(p_ag_tr)
    ag_texts_all = tab_ag_tr.column("text").to_pylist()
    ag_lbls_all = np.array(tab_ag_tr.column("label").to_pylist(), dtype=np.int64)
    rng = np.random.default_rng(42)
    keep_idxs = []
    for c in range(4):
        c_idxs = np.where(ag_lbls_all == c)[0]
        keep_idxs.append(rng.choice(c_idxs, size=6000, replace=False))
    keep_flat = np.concatenate(keep_idxs)
    rng.shuffle(keep_flat)
    ag_x_tr = featurize_texts_hashed256([ag_texts_all[i] for i in keep_flat], seq_len=48).half()
    ag_y_tr = torch.from_numpy(ag_lbls_all[keep_flat]).long()

    tab_ag_te = pq.read_table(p_ag_te)
    ag_x_te = featurize_texts_hashed256(tab_ag_te.column("text").to_pylist(), seq_len=48).half()
    ag_y_te = torch.tensor(tab_ag_te.column("label").to_pylist(), dtype=torch.long)

    # 2. Emotion (full 16,000 train + 2,000 test across 6 human emotions)
    p_em_tr = hf_hub_download("dair-ai/emotion", "split/train-00000-of-00001.parquet", repo_type="dataset")
    p_em_te = hf_hub_download("dair-ai/emotion", "split/test-00000-of-00001.parquet", repo_type="dataset")

    tab_em_tr = pq.read_table(p_em_tr)
    em_x_tr = featurize_texts_hashed256(tab_em_tr.column("text").to_pylist(), seq_len=48).half()
    em_y_tr = torch.tensor(tab_em_tr.column("label").to_pylist(), dtype=torch.long)

    tab_em_te = pq.read_table(p_em_te)
    em_x_te = featurize_texts_hashed256(tab_em_te.column("text").to_pylist(), seq_len=48).half()
    em_y_te = torch.tensor(tab_em_te.column("label").to_pylist(), dtype=torch.long)

    torch.save(
        {
            "ag_news": {
                "x_train": ag_x_tr,
                "y_train": ag_y_tr,
                "x_test": ag_x_te,
                "y_test": ag_y_te,
                "class_names": AG_NEWS_NAMES,
            },
            "emotion": {
                "x_train": em_x_tr,
                "y_train": em_y_tr,
                "x_test": em_x_te,
                "y_test": em_y_te,
                "class_names": EMOTION_NAMES,
            },
        },
        out_p,
    )
    log(
        f"[Real Text] Saved {out_p} in {time.time() - t0:.1f}s | ag_news={ag_x_tr.shape}, emotion={em_x_tr.shape}"
    )


def prepare_real_tabular() -> None:
    out_p = DATA_DIR / "tabular_real_fast.pt"
    if out_p.is_file():
        log(f"[skip] {out_p} exists")
        return
    t0 = time.time()

    # 1. UCI Breast Cancer (first 24 standardized clinical features)
    bc = load_breast_cancer()
    x_tr, x_te, y_tr, y_te = train_test_split(
        bc.data[:, :24], bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    sc1 = StandardScaler().fit(x_tr)
    bc_data = {
        "x_train": torch.tensor(sc1.transform(x_tr), dtype=torch.float32),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "x_test": torch.tensor(sc1.transform(x_te), dtype=torch.float32),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "class_names": ["malignant tumor", "benign tissue"],
    }

    # 2. UCI Wine Chemistry (13 raw + 11 quadratic/interaction features = 24 standardized features)
    wine = load_wine()
    wx = wine.data
    inter = wx[:, :11] * wx[:, 1:12]
    wx24 = np.concatenate([wx, inter], axis=1)
    wx_tr, wx_te, wy_tr, wy_te = train_test_split(
        wx24, wine.target, test_size=0.25, random_state=42, stratify=wine.target
    )
    sc2 = StandardScaler().fit(wx_tr)
    wine_data = {
        "x_train": torch.tensor(sc2.transform(wx_tr), dtype=torch.float32),
        "y_train": torch.tensor(wy_tr, dtype=torch.long),
        "x_test": torch.tensor(sc2.transform(wx_te), dtype=torch.float32),
        "y_test": torch.tensor(wy_te, dtype=torch.long),
        "class_names": ["barolo cultivar", "grignolino cultivar", "barbera cultivar"],
    }

    # 3. UCI Optical Digits PCA-24 (10 classes)
    dig = load_digits()
    dx_tr, dx_te, dy_tr, dy_te = train_test_split(
        dig.data, dig.target, test_size=0.25, random_state=42, stratify=dig.target
    )
    pca = PCA(n_components=24, random_state=42).fit(dx_tr)
    sc3 = StandardScaler().fit(pca.transform(dx_tr))
    digits_data = {
        "x_train": torch.tensor(sc3.transform(pca.transform(dx_tr)), dtype=torch.float32),
        "y_train": torch.tensor(dy_tr, dtype=torch.long),
        "x_test": torch.tensor(sc3.transform(pca.transform(dx_te)), dtype=torch.float32),
        "y_test": torch.tensor(dy_te, dtype=torch.long),
        "class_names": [f"tabular digit {i}" for i in range(10)],
    }

    torch.save(
        {"breast_cancer": bc_data, "wine": wine_data, "digits24": digits_data},
        out_p,
    )
    log(f"[Real Tabular] Saved {out_p} in {time.time() - t0:.1f}s")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prepare_cifar100()
    prepare_fashion_mnist()
    prepare_real_audio()
    prepare_real_text()
    prepare_real_tabular()
    log("All v0.2 multimodal real datasets ready!")


if __name__ == "__main__":
    main()

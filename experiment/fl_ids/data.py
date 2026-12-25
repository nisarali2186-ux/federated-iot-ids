"""Dataset loading, preprocessing, splitting and Dirichlet partitioning.

Supported datasets
------------------
cic_iot2023  : folder with the CIC-IoT2023 CSV files (Merged01.csv ...). Label column "label".
edge_iiotset : the "DNN-EdgeIIoT-dataset.csv" file (or its folder). Label column "Attack_type".
synthetic    : generated data, ONLY for smoke tests of the pipeline. Never report its numbers.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# Raw dataset container
# --------------------------------------------------------------------------- #


@dataclass
class RawDataset:
    X: np.ndarray                # float32, un-scaled
    y: np.ndarray                # int64 class ids
    groups: np.ndarray | None    # e.g. source-file id, used for group-aware splits
    classes: list                # class names, index = class id
    benign_idx: int | None
    name: str


CIC_COARSE_RULES = [
    ("BenignTraffic", "Benign"),
    ("DDoS", "DDoS"), ("DoS", "DoS"), ("Mirai", "Mirai"),
    ("Recon", "Recon"), ("VulnerabilityScan", "Recon"),
    ("MITM", "Spoofing"), ("DNS_Spoofing", "Spoofing"),
    ("DictionaryBruteForce", "BruteForce"),
    ("BrowserHijacking", "Web"), ("Backdoor", "Web"), ("XSS", "Web"),
    ("SqlInjection", "Web"), ("CommandInjection", "Web"), ("Uploading", "Web"),
]


def _coarse_cic(label: str) -> str:
    for prefix, name in CIC_COARSE_RULES:
        if str(label).startswith(prefix):
            return name
    return "Other"


def _numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")
    return df


def _finish(df, labels, groups, name, benign_name):
    """Encode labels, drop tiny classes, return RawDataset."""
    feats = _numeric_frame(df)
    labels = pd.Series(np.asarray(labels).astype(str))
    keep_cls = labels.value_counts()
    keep_cls = keep_cls[keep_cls >= 50].index
    mask = labels.isin(keep_cls).to_numpy()
    feats, labels = feats.loc[mask].reset_index(drop=True), labels[mask].reset_index(drop=True)
    groups = None if groups is None else np.asarray(groups)[mask]
    # drop duplicate rows (same features and label)
    dup = feats.assign(_y=labels).duplicated().to_numpy()
    feats, labels = feats.loc[~dup].reset_index(drop=True), labels[~dup].reset_index(drop=True)
    groups = None if groups is None else groups[~dup]
    classes = sorted(labels.unique().tolist())
    cid = {c: i for i, c in enumerate(classes)}
    y = labels.map(cid).to_numpy(dtype=np.int64)
    benign_idx = cid.get(benign_name)
    return RawDataset(feats.to_numpy(dtype=np.float32), y, groups, classes, benign_idx, name)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


def load_cic_iot2023(path: str, max_rows: int, seed: int, coarse: bool = True) -> RawDataset:
    files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {path}")
    per_file = max(1, max_rows // len(files))
    frames, groups = [], []
    for gi, f in enumerate(files):
        df = pd.read_csv(f, low_memory=False)
        if len(df) > per_file:
            df = df.sample(n=per_file, random_state=seed)
        # Per-class-folder release has no label column: the class is the file name prefix.
        if "label" not in df.columns and "Label" not in df.columns:
            df["label"] = os.path.basename(f)
        frames.append(df)
        groups.append(np.full(len(df), gi))
    df = pd.concat(frames, ignore_index=True)
    groups = np.concatenate(groups)
    lab_col = "label" if "label" in df.columns else "Label"
    labels = df.pop(lab_col)
    if coarse:
        labels = labels.map(_coarse_cic)
    return _finish(df, labels, groups, "cic_iot2023", "Benign" if coarse else "BenignTraffic")


EDGE_DROP = [
    "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
    "http.request.uri.query", "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport",
    "udp.port", "mqtt.msg",
]


def load_edge_iiotset(path: str, max_rows: int, seed: int) -> RawDataset:
    if os.path.isdir(path):
        cands = glob.glob(os.path.join(path, "**", "DNN-EdgeIIoT-dataset.csv"), recursive=True)
        if not cands:
            cands = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
        if not cands:
            raise FileNotFoundError(f"No CSV found under {path}")
        path = cands[0]
    df = pd.read_csv(path, low_memory=False)
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed)
    labels = df.pop("Attack_type")
    df = df.drop(columns=[c for c in ["Attack_label"] + EDGE_DROP if c in df.columns])
    return _finish(df, labels, None, "edge_iiotset", "Normal")


def make_synthetic(n: int = 60000, n_features: int = 40, seed: int = 0) -> RawDataset:
    """Imbalanced multi-class Gaussian data. SMOKE TESTS ONLY."""
    rng = np.random.default_rng(seed)
    priors = np.array([0.50, 0.20, 0.12, 0.08, 0.06, 0.04])
    y = rng.choice(len(priors), size=n, p=priors)
    means = rng.normal(0, 1.5, size=(len(priors), n_features))
    groups = rng.integers(0, 5, size=n)
    shift = rng.normal(0, 0.3, size=(5, n_features))
    X = means[y] + rng.normal(0, 1.0, size=(n, n_features)) + shift[groups]
    classes = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Web"]
    return RawDataset(X.astype(np.float32), y.astype(np.int64), groups, classes, 0, "synthetic")


@lru_cache(maxsize=4)
def load_raw(name: str, path: str, max_rows: int, load_seed: int = 0) -> RawDataset:
    if name == "synthetic":
        return make_synthetic(seed=load_seed)
    if name == "cic_iot2023":
        return load_cic_iot2023(path, max_rows, load_seed)
    if name == "edge_iiotset":
        return load_edge_iiotset(path, max_rows, load_seed)
    raise ValueError(f"Unknown dataset {name}")


# --------------------------------------------------------------------------- #
# Splitting + preprocessing (all statistics fitted on TRAIN only)
# --------------------------------------------------------------------------- #


def split_and_scale(raw: RawDataset, seed: int, group_split: bool = False) -> dict:
    X, y, g = raw.X, raw.y, raw.groups
    idx = np.arange(len(y))
    if group_split and g is not None:
        rng = np.random.default_rng(seed)
        ug = rng.permutation(np.unique(g))
        n_test = max(1, int(round(0.2 * len(ug))))
        n_val = max(1, int(round(0.1 * len(ug))))
        te_g, va_g, tr_g = ug[:n_test], ug[n_test:n_test + n_val], ug[n_test + n_val:]
        tr, va, te = (idx[np.isin(g, s)] for s in (tr_g, va_g, te_g))
    else:
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.125, stratify=y[tr], random_state=seed)

    Xtr = X[tr].copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def prep(A):
        A = A.copy()
        bad = np.isnan(A)
        if bad.any():
            A[bad] = np.take(med, np.where(bad)[1])
        return A

    Xtr_i = prep(Xtr)
    std = Xtr_i.std(axis=0)
    keep = std > 1e-8  # drop constant columns (decided on train only)
    mean = Xtr_i.mean(axis=0)

    def scale(A):
        A = (prep(A) - mean) / np.where(std > 1e-8, std, 1.0)
        return np.clip(A[:, keep], -10, 10).astype(np.float32)

    out = {
        "X_train": scale(X[tr]), "y_train": y[tr],
        "X_val": scale(X[va]), "y_val": y[va],
        "X_test": scale(X[te]), "y_test": y[te],
        "n_classes": len(raw.classes), "classes": raw.classes, "benign_idx": raw.benign_idx,
        "n_features": int(keep.sum()), "name": raw.name,
    }
    return out


# --------------------------------------------------------------------------- #
# Dirichlet label partition
# --------------------------------------------------------------------------- #


def dirichlet_partition(y: np.ndarray, n_clients: int, alpha, rng: np.random.Generator,
                        min_size: int = 20, max_tries: int = 100) -> list:
    """Label-skew partition. alpha None/inf -> IID. Smaller alpha -> more skew."""
    n = len(y)
    if alpha is None or np.isinf(alpha):
        return [a for a in np.array_split(rng.permutation(n), n_clients)]
    classes = np.unique(y)
    parts = None
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            ids = np.where(y == c)[0]
            rng.shuffle(ids)
            p = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(ids, cuts)):
                parts[i].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    else:  # fallback: move samples from the largest client to starving ones
        for i in range(n_clients):
            while len(parts[i]) < min_size:
                j = int(np.argmax([len(p) for p in parts]))
                parts[i].append(parts[j].pop())
    return [np.array(p, dtype=np.int64) for p in parts]

"""Local training, robust aggregation, attacks, DP noise calibration and metrics."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .model import get_vec, set_vec

# --------------------------------------------------------------------------- #
# Local training
# --------------------------------------------------------------------------- #


def class_balanced_weights(y: np.ndarray, n_classes: int, beta: float | None) -> torch.Tensor:
    """alpha_c = (1-beta)/(1-beta^n_c) (Cui et al., 2019), rescaled so the mean sample weight is 1."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if beta is None:
        return torch.ones(n_classes)
    w = np.zeros(n_classes)
    present = counts > 0
    w[present] = (1.0 - beta) / (1.0 - np.power(beta, counts[present]))
    mean_w = float((w * counts).sum() / counts.sum())
    w = w / mean_w
    return torch.tensor(w, dtype=torch.float32)


def local_train(model, global_vec, X, y, n_classes, *, epochs=2, bs=128, lr=0.02, momentum=0.9,
                mu=0.0, cb_beta=None, dp_sigma=None, dp_clip=1.0, seed=0):
    """Train `model` locally starting at `global_vec`. Returns (delta, n_samples, train_seconds).

    mu        : FedProx proximal weight (0 disables).
    cb_beta   : class-balanced loss beta (None disables).
    dp_sigma  : noise multiplier for per-sample-clipped DP-SGD (None disables DP).
    """
    t0 = time.perf_counter()
    set_vec(model, global_vec)
    model.train()
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    n = len(yt)
    alpha = class_balanced_weights(y, n_classes, cb_beta)
    glob = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    names = [k for k, _ in model.named_parameters()]

    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            xb, yb = Xt[b], yt[b]
            wb = alpha[yb]
            opt.zero_grad(set_to_none=True)
            if dp_sigma is None:
                loss = (F.cross_entropy(model(xb), yb, reduction="none") * wb).mean()
                loss.backward()
            else:
                params = {k: v.detach() for k, v in model.named_parameters()}

                def loss_fn(p, x, t, w):
                    out = functional_call(model, p, (x.unsqueeze(0),))
                    return F.cross_entropy(out, t.unsqueeze(0), reduction="none")[0] * w

                gs = vmap(grad(loss_fn), in_dims=(None, 0, 0, 0))(params, xb, yb, wb)
                norms = torch.sqrt(sum((gs[k].flatten(1) ** 2).sum(1) for k in names))
                factor = (dp_clip / (norms + 1e-6)).clamp(max=1.0)
                for k, p in model.named_parameters():
                    gsum = (gs[k] * factor.view(-1, *([1] * (gs[k].dim() - 1)))).sum(0)
                    noise = torch.randn(gsum.shape, generator=g) * dp_sigma * dp_clip
                    p.grad = (gsum + noise) / len(b)
            if mu > 0:
                for p, p0 in zip(model.parameters(), glob):
                    p.grad.add_(p.detach() - p0, alpha=mu)
            opt.step()
    delta = get_vec(model) - np.asarray(global_vec, dtype=np.float32)
    return delta, n, time.perf_counter() - t0


def dp_noise_multiplier(eps: float, delta: float, sample_rate: float, steps: int) -> float:
    """Noise multiplier for DP-SGD under an RDP accountant (opacus). Conservative: ignores
    amplification by client sub-sampling and treats shuffled mini-batches as Poisson sampling."""
    from opacus.accountants.utils import get_noise_multiplier
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(get_noise_multiplier(target_epsilon=eps, target_delta=delta,
                                              sample_rate=min(1.0, sample_rate), steps=max(1, steps),
                                              accountant="rdp"))
        except Exception:
            return 50.0


# --------------------------------------------------------------------------- #
# Attacks
# --------------------------------------------------------------------------- #


def pick_attackers(n_clients: int, share: float, seed: int) -> set:
    n = int(round(share * n_clients))
    if n <= 0:
        return set()
    rng = np.random.default_rng(10_000 + seed)
    return set(rng.choice(n_clients, size=n, replace=False).tolist())


def flip_labels(y: np.ndarray, benign_idx, n_classes: int) -> np.ndarray:
    """Benign -> most common attack class of the client; every attack -> benign."""
    if benign_idx is None:
        return (y + 1) % n_classes
    y2 = y.copy()
    is_b = y == benign_idx
    atk = y[~is_b]
    target = int(np.bincount(atk).argmax()) if len(atk) else (benign_idx + 1) % n_classes
    y2[~is_b] = benign_idx
    y2[is_b] = target
    return y2


def poison_update(delta: np.ndarray, scale: float) -> np.ndarray:
    """Scaled sign-flipping model-poisoning attack."""
    return (-scale * delta).astype(np.float32)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def aggregate(deltas: list, weights: list, method: str = "mean", clip_mult: float = 1.0,
              trim_rho: float = 0.2) -> np.ndarray:
    """method: 'mean' (FedAvg, weighted) or 'clip_trim' (norm clipping + coordinate-wise trimmed mean).

    Clipping bound C = clip_mult * median(update norms) in the round (no hand-tuned constant).
    """
    D = np.stack(deltas).astype(np.float32)
    if method == "mean":
        w = np.asarray(weights, dtype=np.float64)
        return (D * (w / w.sum())[:, None]).sum(0).astype(np.float32)
    norms = np.linalg.norm(D, axis=1)
    C = clip_mult * float(np.median(norms))
    D = D * np.minimum(1.0, C / np.maximum(norms, 1e-12))[:, None]
    m = D.shape[0]
    k = int(math.ceil(trim_rho * m))
    k = min(k, (m - 1) // 2)
    if k == 0:
        return D.mean(0)
    S = np.sort(D, axis=0)
    return S[k:m - k].mean(0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


@torch.no_grad()
def predict_proba(model, X, bs=8192):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        out.append(torch.softmax(model(torch.from_numpy(X[s:s + bs])), dim=1).numpy())
    return np.concatenate(out)


def evaluate(model, X, y, n_classes, benign_idx, full: bool = False) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
    P = predict_proba(model, X)
    pred = P.argmax(1)
    res = {"macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
           "accuracy": float(accuracy_score(y, pred))}
    if not full:
        return res
    labs = list(range(n_classes))
    rec = recall_score(y, pred, labels=labs, average=None, zero_division=0)
    res["per_class_recall"] = [float(r) for r in rec]
    if benign_idx is not None and (y == benign_idx).any():
        res["fpr"] = float(((pred != benign_idx) & (y == benign_idx)).sum() / (y == benign_idx).sum())
    else:
        res["fpr"] = None
    try:
        present = np.unique(y)
        Pn = P[:, present] / np.clip(P[:, present].sum(1, keepdims=True), 1e-12, None)
        res["auc_macro_ovr"] = float(roc_auc_score(y, Pn, multi_class="ovr", labels=present, average="macro"))
    except Exception:
        res["auc_macro_ovr"] = None
    res["confusion"] = confusion_matrix(y, pred, labels=labs).tolist()
    return res

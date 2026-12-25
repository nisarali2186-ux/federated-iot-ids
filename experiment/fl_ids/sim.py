"""In-process federated simulator used for the large experiment sweeps.

It uses exactly the same training, codec and aggregation code as the Flower apps in
`fl_ids/flower_app`, but runs hundreds of configurations quickly on one machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from .codec import decode_update, encode_update
from .core import (aggregate, dp_noise_multiplier, evaluate, flip_labels, local_train, pick_attackers,
                   poison_update)
from .data import dirichlet_partition, load_raw, split_and_scale
from .model import CNN1D, get_vec, n_params, set_vec

DEFAULTS = dict(
    dataset="synthetic", data_path="", max_rows=300_000, seed=0, group_split=False,
    n_clients=20, frac=0.3, rounds=30, epochs=2, bs=128, lr=0.02,
    alpha=None,                    # Dirichlet concentration; None = IID
    method="proposed",             # centralized | fedavg | fedprox | proposed | custom
    mu=0.01, cb_beta=0.999, agg="clip_trim", trim_rho=None, clip_mult=1.0,
    k_frac=0.1, bits=8,
    dp_eps=None, dp_delta=1e-5, dp_clip=1.0, dp_lr=0.1,   # DP-SGD with clip 1 needs a larger step size
    attack="none", attacker_share=0.0, poison_scale=5.0,
    group="adhoc", save_model=False,
)

PRESETS = {
    "fedavg": dict(mu=0.0, cb_beta=None, agg="mean", k_frac=1.0, bits=32),
    "fedprox": dict(mu=0.01, cb_beta=None, agg="mean", k_frac=1.0, bits=32),
    "proposed": dict(mu=0.01, cb_beta=0.999, agg="clip_trim", k_frac=0.1, bits=8),
}


def resolve(cfg: dict) -> dict:
    c = {**DEFAULTS, **cfg}
    if c["method"] in PRESETS:
        # presets only fill values the caller did not set explicitly
        for k, v in PRESETS[c["method"]].items():
            if k not in cfg:
                c[k] = v
    if c["trim_rho"] is None:  # "slightly above the assumed attacker share"
        c["trim_rho"] = min(0.45, c["attacker_share"] + 0.1) if c["attacker_share"] > 0 else 0.1
    return c


def run_id(cfg: dict) -> str:
    c = resolve(cfg)
    keys = {k: c[k] for k in sorted(c) if k not in ("save_model", "group")}
    h = hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]
    a = "iid" if c["alpha"] is None else f"a{c['alpha']}"
    return f"{c['dataset']}_{c['method']}_{a}_{c['attack']}{c['attacker_share']}_s{c['seed']}_{h}"


def _train_central(model, S, c, nC):
    """Centralised reference: same model, pooled training data, same number of data passes."""
    passes = max(1, int(round(c["rounds"] * c["frac"] * c["epochs"])))
    gvec = get_vec(model)
    delta, n, _ = local_train(model, gvec, S["X_train"], S["y_train"], nC, epochs=passes, bs=c["bs"],
                              lr=c["lr"], mu=0.0, cb_beta=None, seed=c["seed"])
    return gvec + delta


def run_experiment(cfg: dict, out_dir: str | None = None) -> dict:
    c = resolve(cfg)
    rid = run_id(cfg)
    if out_dir:
        path = os.path.join(out_dir, "runs", rid + ".json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    torch.set_num_threads(1)
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    t_start = time.perf_counter()

    raw = load_raw(c["dataset"], c["data_path"], c["max_rows"], 0)
    S = split_and_scale(raw, c["seed"], c["group_split"])
    nC, nF, benign = S["n_classes"], S["n_features"], S["benign_idx"]
    model = CNN1D(nF, nC)
    P = n_params(model)
    rng = np.random.default_rng(c["seed"])
    val_idx = rng.choice(len(S["y_val"]), size=min(20000, len(S["y_val"])), replace=False)
    Xv, yv = S["X_val"][val_idx], S["y_val"][val_idx]

    curve, up_total, down_total, train_times = [], 0, 0, []
    gvec = get_vec(model)

    if c["method"] == "centralized":
        gvec = _train_central(model, S, c, nC)
        set_vec(model, gvec)
        curve.append({"round": 0, **evaluate(model, Xv, yv, nC, benign)})
    else:
        K = c["n_clients"]
        parts = dirichlet_partition(S["y_train"], K, c["alpha"], rng)
        attackers = pick_attackers(K, c["attacker_share"], c["seed"]) if c["attack"] != "none" else set()
        Xc = [S["X_train"][p] for p in parts]
        yc = [S["y_train"][p] for p in parts]
        if c["attack"] == "label_flip":
            for k in attackers:
                yc[k] = flip_labels(yc[k], benign, nC)
        m = max(2, int(round(c["frac"] * K)))
        # DP noise multipliers (one per client, from its own data size)
        sigmas = [None] * K
        if c["dp_eps"] is not None and not math.isinf(c["dp_eps"]):
            for k in range(K):
                steps = int(math.ceil(c["rounds"] * c["frac"])) * c["epochs"] * int(math.ceil(len(yc[k]) / c["bs"]))
                sigmas[k] = dp_noise_multiplier(c["dp_eps"], c["dp_delta"], c["bs"] / len(yc[k]), steps)
        residual = [None] * K
        for r in range(1, c["rounds"] + 1):
            sel = rng.choice(K, size=m, replace=False)
            deltas, ws = [], []
            for k in sel:
                d, n, tt = local_train(model, gvec, Xc[k], yc[k], nC, epochs=c["epochs"], bs=c["bs"],
                                       lr=(c["dp_lr"] if sigmas[k] is not None else c["lr"]),
                                       mu=c["mu"], cb_beta=c["cb_beta"], dp_sigma=sigmas[k],
                                       dp_clip=c["dp_clip"], seed=c["seed"] * 1000 + r * 31 + int(k))
                train_times.append(tt)
                if c["attack"] == "model_poison" and int(k) in attackers:
                    d = poison_update(d, c["poison_scale"])
                payload, residual[k], nbytes = encode_update(d, residual[k], c["k_frac"], c["bits"])
                deltas.append(decode_update(payload))
                ws.append(n)
                up_total += nbytes
                down_total += 4 * P
            gvec = gvec + aggregate(deltas, ws, c["agg"], c["clip_mult"], c["trim_rho"])
            set_vec(model, gvec)
            curve.append({"round": r, **evaluate(model, Xv, yv, nC, benign), "up_bytes_cum": up_total})
        set_vec(model, gvec)

    final = evaluate(model, S["X_test"], S["y_test"], nC, benign, full=True)
    n_updates = c["rounds"] * max(2, int(round(c["frac"] * c["n_clients"]))) if c["method"] != "centralized" else 0
    res = {
        "run_id": rid, "cfg": c, "final": final, "curve": curve,
        "n_params": P, "model_bytes_fp32": 4 * P, "classes": S["classes"],
        "comm": {"up_total_bytes": up_total, "down_total_bytes": down_total,
                 "up_per_update_bytes": (up_total / n_updates) if n_updates else None,
                 "n_updates": n_updates},
        "train_time_per_client_round_s_host": float(np.mean(train_times)) if train_times else None,
        "wall_time_s": time.perf_counter() - t_start,
    }
    if out_dir:
        os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
        with open(os.path.join(out_dir, "runs", rid + ".json"), "w") as f:
            json.dump(res, f)
        if c["save_model"]:
            os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "n_features": nF, "n_classes": nC},
                       os.path.join(out_dir, "models", rid + ".pt"))
    return res


def main():
    ap = argparse.ArgumentParser(description="Run ONE federated IDS experiment")
    ap.add_argument("--out", default="results")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", action="store_true")
        elif v is None:
            ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = vars(ap.parse_args())
    out = a.pop("out")
    cfg = {k.replace("-", "_"): v for k, v in a.items() if v is not None and v is not False}
    res = run_experiment(cfg, out)
    f = res["final"]
    print(json.dumps({"run_id": res["run_id"], "macro_f1": f["macro_f1"], "accuracy": f["accuracy"],
                      "fpr": f["fpr"], "up_per_update_bytes": res["comm"]["up_per_update_bytes"],
                      "wall_time_s": round(res["wall_time_s"], 1)}, indent=2))


if __name__ == "__main__":
    main()

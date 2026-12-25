"""Flower ClientApp: local training + update compression (+ optional DP / simulated attacker)."""
import json
import os

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fl_ids.codec import encode_update
from fl_ids.core import dp_noise_multiplier, local_train, poison_update
from fl_ids.model import CNN1D

app = ClientApp()


def _load_shard(shard_dir: str, pid: int):
    z = np.load(os.path.join(shard_dir, f"client_{pid}.npz"))
    return z["X"], z["y"], bool(int(z["is_attacker"])), str(z["attack"])


@app.train()
def train(msg: Message, context: Context) -> Message:
    rc, cfg = context.run_config, msg.content["config"]
    pid = int(context.node_config["partition-id"])
    X, y, is_attacker, attack = _load_shard(os.path.join(rc["shard-dir"]), pid)

    n_classes = int(json.load(open(os.path.join(rc["shard-dir"], "meta.json")))["n_classes"])
    model = CNN1D(X.shape[1], n_classes)
    gvec = msg.content["arrays"].to_numpy_ndarrays()[0].astype(np.float32)

    sigma = None
    eps = float(cfg.get("dp-eps", 0.0))
    if eps > 0:
        steps = int(np.ceil(cfg["total-rounds"] * cfg["fraction"])) * int(cfg["epochs"]) * int(np.ceil(len(y) / cfg["bs"]))
        sigma = dp_noise_multiplier(eps, 1e-5, cfg["bs"] / len(y), steps)

    delta, n, secs = local_train(model, gvec, X, y, n_classes, epochs=int(cfg["epochs"]), bs=int(cfg["bs"]),
                                 lr=(float(cfg["dp-lr"]) if sigma is not None else float(cfg["lr"])), mu=float(cfg["mu"]),
                                 cb_beta=(float(cfg["cb-beta"]) if cfg["cb-beta"] > 0 else None),
                                 dp_sigma=sigma, seed=int(cfg["server-round"]) * 100 + pid)
    if is_attacker and attack == "model_poison":
        delta = poison_update(delta, float(cfg["poison-scale"]))

    # error-feedback residual is kept in the client's persistent state
    res = None
    if "residual" in context.state:
        res = context.state["residual"].to_numpy_ndarrays()[0]
    payload, new_res, nbytes = encode_update(delta, res, float(cfg["k-frac"]), int(cfg["bits"]))
    context.state["residual"] = ArrayRecord([new_res])

    if "dense" in payload:
        arrays = [payload["dense"]]
    else:
        idx = payload["idx"] if payload["idx"] is not None else np.zeros(0, np.int32)
        arrays = [idx, payload["q"], np.array([payload["scale"]], np.float32), np.array([payload["P"]], np.int64)]
    metrics = MetricRecord({"num-examples": int(n), "train-seconds": float(secs), "payload-bytes": int(nbytes)})
    return Message(content=RecordDict({"arrays": ArrayRecord(arrays), "metrics": metrics}), reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    # Evaluation is done centrally on the server test set; clients return an empty metric record.
    return Message(content=RecordDict({"metrics": MetricRecord({"num-examples": 1})}), reply_to=msg)

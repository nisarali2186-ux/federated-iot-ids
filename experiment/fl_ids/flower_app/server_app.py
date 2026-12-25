"""Flower ServerApp: robust aggregation (norm clipping + trimmed mean) of compressed updates.

Run in simulation:   flwr run .
Run on real devices: see README (SuperLink on the laptop, one SuperNode per Raspberry Pi).
"""
import json
import os
import time

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from fl_ids.codec import decode_update
from fl_ids.core import aggregate, evaluate
from fl_ids.model import CNN1D, get_vec, set_vec

app = ServerApp()


class RobustCompressedFedAvg(FedAvg):
    """Decodes sparse/quantised client updates, then clips + trimmed-mean (or plain mean) aggregates them."""

    def __init__(self, *, agg="clip_trim", trim_rho=0.2, clip_mult=1.0, log=None, **kw):
        super().__init__(**kw)
        self.agg, self.trim_rho, self.clip_mult = agg, trim_rho, clip_mult
        self._global = None
        self.log = log if log is not None else []

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()[0].astype(np.float32)
        self._t0 = time.time()
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            return None, None
        deltas, ws, up, tsec = [], [], 0, []
        for m in valid:
            arrs = m.content["arrays"].to_numpy_ndarrays()
            if len(arrs) == 1:
                payload = {"dense": arrs[0]}
            else:
                idx = arrs[0].astype(np.int32) if len(arrs[0]) else None
                payload = {"idx": idx, "q": arrs[1], "scale": np.float32(arrs[2][0]), "P": int(arrs[3][0])}
            deltas.append(decode_update(payload))
            met = m.content["metrics"]
            ws.append(int(met["num-examples"])); up += int(met["payload-bytes"]); tsec.append(float(met["train-seconds"]))
        new = self._global + aggregate(deltas, ws, self.agg, self.clip_mult, self.trim_rho)
        self.log.append({"round": server_round, "uplink_bytes": up, "n_clients": len(valid),
                         "mean_client_train_s": float(np.mean(tsec)), "round_wall_s": time.time() - self._t0})
        return ArrayRecord([new]), MetricRecord({"uplink-bytes": up})


@app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    shard = rc["shard-dir"]
    meta = json.load(open(os.path.join(shard, "meta.json")))
    test = np.load(os.path.join(shard, "server_test.npz"))
    model = CNN1D(meta["n_features"], meta["n_classes"])
    torch.manual_seed(int(rc["seed"]))
    rounds = int(rc["num-server-rounds"])
    log = []

    def eval_fn(server_round, arrays):
        set_vec(model, arrays.to_numpy_ndarrays()[0])
        r = evaluate(model, test["X"], test["y"], meta["n_classes"], meta["benign_idx"])
        return MetricRecord({"macro-f1": r["macro_f1"], "accuracy": r["accuracy"]})

    strategy = RobustCompressedFedAvg(agg=str(rc["agg"]), trim_rho=float(rc["trim-rho"]), clip_mult=1.0, log=log,
                                      fraction_train=float(rc["fraction"]), fraction_evaluate=0.0,
                                      min_available_nodes=meta["clients"], min_train_nodes=2)
    train_cfg = ConfigRecord({
        "epochs": int(rc["epochs"]), "bs": int(rc["bs"]), "lr": float(rc["lr"]), "mu": float(rc["mu"]),
        "cb-beta": float(rc["cb-beta"]), "k-frac": float(rc["k-frac"]), "bits": int(rc["bits"]),
        "dp-eps": float(rc["dp-eps"]), "dp-lr": float(rc["dp-lr"]), "poison-scale": float(rc["poison-scale"]),
        "total-rounds": rounds, "fraction": float(rc["fraction"])})
    init = ArrayRecord([get_vec(model)])
    result = strategy.start(grid=grid, initial_arrays=init, num_rounds=rounds, train_config=train_cfg,
                            evaluate_fn=eval_fn)

    out = rc["out-dir"]
    os.makedirs(out, exist_ok=True)
    set_vec(model, result.arrays.to_numpy_ndarrays()[0])
    final = evaluate(model, test["X"], test["y"], meta["n_classes"], meta["benign_idx"], full=True)
    torch.save({"state_dict": model.state_dict(), "n_features": meta["n_features"], "n_classes": meta["n_classes"]},
               os.path.join(out, "flower_final_model.pt"))
    json.dump({"final_test": final, "rounds": log, "meta": meta,
               "total_uplink_bytes": int(sum(r["uplink_bytes"] for r in log))},
              open(os.path.join(out, "flower_run.json"), "w"), indent=2)
    print(f"Flower run done. Final test macro-F1 = {final['macro_f1']:.4f}; wrote {out}/flower_run.json")

"""Update compression: top-k sparsification + k-bit quantization + error feedback.

`encode_update` returns the payload that would be sent on the wire and its exact size in bytes.
Dense float32 updates cost 4*P bytes. Sparse updates cost k*(4 index + value bytes) (+4 for the scale).
"""
from __future__ import annotations

import numpy as np


def encode_update(vec: np.ndarray, residual: np.ndarray | None, k_frac: float = 1.0, bits: int = 32):
    P = vec.size
    v = vec.astype(np.float32) + (residual if residual is not None else 0.0)
    if k_frac >= 1.0 and bits >= 32:
        return {"dense": v}, np.zeros(P, np.float32), 4 * P
    k = P if k_frac >= 1.0 else max(1, int(round(k_frac * P)))
    if k == P:
        idx, vals = None, v
    else:
        idx = np.argpartition(np.abs(v), P - k)[P - k:].astype(np.int32)
        vals = v[idx]
    scale = np.float32(1.0)
    if bits == 8:
        scale = np.float32(max(float(np.abs(vals).max()), 1e-12) / 127.0)
        q = np.clip(np.rint(vals / scale), -127, 127).astype(np.int8)
        deq, vbytes = q.astype(np.float32) * scale, 1
    elif bits == 16:
        q = vals.astype(np.float16)
        deq, vbytes = q.astype(np.float32), 2
    else:
        q = vals.astype(np.float32)
        deq, vbytes = q, 4
    dec = deq if idx is None else np.zeros(P, np.float32)
    if idx is not None:
        dec[idx] = deq
    new_res = (v - dec).astype(np.float32)
    nbytes = k * vbytes + (0 if idx is None else 4 * k) + (4 if bits == 8 else 0)
    return {"idx": idx, "q": q, "scale": scale, "P": P}, new_res, int(nbytes)


def decode_update(payload: dict) -> np.ndarray:
    if "dense" in payload:
        return payload["dense"].astype(np.float32)
    P, idx, q, scale = payload["P"], payload["idx"], payload["q"], payload["scale"]
    deq = q.astype(np.float32) * np.float32(scale)
    if idx is None:
        return deq
    out = np.zeros(P, np.float32)
    out[idx] = deq
    return out

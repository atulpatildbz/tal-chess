"""Pure-NumPy runtime inference for TalPolicyNet (no PyTorch dependency needed).

Loads BatchNorm-folded weights from `tal/models/tal_policy_np.npz` and evaluates
the 6-block 64-channel SE-ResNet + Bilinear Spatial Policy Head in ~1-2 ms using
NumPy / Apple Accelerate BLAS.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _conv3x3(x: np.ndarray, w_mat: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast padded 3x3 conv on (C_in, 8, 8) using im2col + BLAS GEMM -> (C_out, 8, 8)."""
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    win = sliding_window_view(padded, (3, 3), axis=(1, 2))
    cols = np.ascontiguousarray(win.transpose(0, 3, 4, 1, 2).reshape(-1, 64))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = (w_mat @ cols + b[:, None]).reshape(-1, 8, 8)
    return out


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


class NumpyTalPolicyNet:
    def __init__(self, weights_path: Path | str) -> None:
        z = np.load(weights_path)
        self.num_blocks = int(z["num_blocks"])
        self.se_every = int(z["se_every"])
        self.head_dim = int(z["head_dim"])
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Pre-reshape conv kernels to (C_out, C_in * 9) for direct BLAS GEMM
        self.stem_w = z["stem_w"].reshape(z["stem_w"].shape[0], -1).astype(np.float32)
        self.stem_b = z["stem_b"].astype(np.float32)

        self.blocks = []
        for i in range(self.num_blocks):
            blk = {
                "c1_w": z[f"b{i}_c1_w"].reshape(z[f"b{i}_c1_w"].shape[0], -1).astype(np.float32),
                "c1_b": z[f"b{i}_c1_b"].astype(np.float32),
                "c2_w": z[f"b{i}_c2_w"].reshape(z[f"b{i}_c2_w"].shape[0], -1).astype(np.float32),
                "c2_b": z[f"b{i}_c2_b"].astype(np.float32),
                "use_se": f"b{i}_se1_w" in z,
            }
            if blk["use_se"]:
                blk["se1_w"] = z[f"b{i}_se1_w"].astype(np.float32)
                blk["se1_b"] = z[f"b{i}_se1_b"].astype(np.float32)
                blk["se2_w"] = z[f"b{i}_se2_w"].astype(np.float32)
                blk["se2_b"] = z[f"b{i}_se2_b"].astype(np.float32)
            self.blocks.append(blk)

        self.from_proj_w = z["from_proj_w"].astype(np.float32)  # (D, C)
        self.to_proj_w = z["to_proj_w"].astype(np.float32)      # (D, C)
        self.from_bias_w = z["from_bias_w"].astype(np.float32)  # (1, C)
        self.from_bias_b = z["from_bias_b"].astype(np.float32)  # (1,)
        self.to_bias_w = z["to_bias_w"].astype(np.float32)      # (1, C)
        self.to_bias_b = z["to_bias_b"].astype(np.float32)      # (1,)
        self.geo_bias = z["geo_bias"].astype(np.float32)        # (64, 64)

    def predict_logits(self, planes: np.ndarray) -> np.ndarray:
        """Run forward pass on a single (19, 8, 8) float32 board -> (4096,) float32 logits."""
        h = _relu(_conv3x3(planes, self.stem_w, self.stem_b))
        for blk in self.blocks:
            y = _relu(_conv3x3(h, blk["c1_w"], blk["c1_b"]))
            y = _conv3x3(y, blk["c2_w"], blk["c2_b"])
            if blk["use_se"]:
                s = y.mean(axis=(1, 2))
                s = _relu(blk["se1_w"] @ s + blk["se1_b"])
                s = blk["se2_w"] @ s + blk["se2_b"]
                c = y.shape[0]
                scale, bias = s[:c], s[c:]
                y = y * _sigmoid(scale)[:, None, None] + bias[:, None, None]
            h = _relu(h + y)

        # (C, 8, 8) -> (64, C)
        tokens = np.ascontiguousarray(h.reshape(h.shape[0], 64).T)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            q = tokens @ self.from_proj_w.T  # (64, D)
            k = tokens @ self.to_proj_w.T    # (64, D)
            logits = (q @ k.T) * self.scale  # (64, 64)
            fb = tokens @ self.from_bias_w.T + self.from_bias_b  # (64, 1)
            tb = (tokens @ self.to_bias_w.T + self.to_bias_b).T  # (1, 64)
        logits = logits + fb + tb + self.geo_bias
        return logits.reshape(4096)

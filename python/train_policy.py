"""Fast two-stage Apple M4 GPU (MPS) trainer for TalPolicyNet.

Hardware-optimized for Apple M4:
- Bitboard-packed datasets in unified RAM (~112 MB total) unpacked with SIMD np.unpackbits
- Pure float32 on MPS (measured faster than fp16 autocast on M4 for 64-ch convnets)
- 64-channel power-of-2 SE-ResNet aligned with Apple Metal SIMD threadgroups
- Stage 1: Pretrain on 320k attacking-GM moves (4 epochs = 1.28M examples, ~2.5 min)
- Stage 2: Fine-tune on all 65,636 pure Mikhail Tal moves (10 epochs, ~1.5 min)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tal.encoding import unpack_bitboards
from tal.model import TalPolicyNet, export_numpy_weights

DATA_DIR = Path("tal/data/processed")
MODELS_DIR = Path("tal/models")


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_npz(path: Path, max_n: int | None = None, seed: int = 42) -> dict[str, np.ndarray]:
    z = np.load(path)
    boards = z["boards"]
    moves = z["moves"].astype(np.int64)
    outcomes = z["outcomes"].astype(np.float32)
    aggr = z["aggr"].astype(np.float32)
    if max_n is not None and len(moves) > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(moves), size=max_n, replace=False)
        boards = boards[idx]
        moves = moves[idx]
        outcomes = outcomes[idx]
        aggr = aggr[idx]
    return {"boards": boards, "moves": moves, "outcomes": outcomes, "aggr": aggr}


@torch.no_grad()
def evaluate(
    model: TalPolicyNet,
    data: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    n = len(data["moves"])
    total_loss = 0.0
    top1 = 0
    top3 = 0
    top5 = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x_np = unpack_bitboards(data["boards"][start:end])
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(data["moves"][start:end]).to(device)

        logits, _, _ = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")

        total_loss += float(loss.item())
        top5_idx = logits.topk(5, dim=-1).indices
        top1 += int((top5_idx[:, 0] == y).sum().item())
        top3 += int((top5_idx[:, :3] == y.unsqueeze(1)).any(dim=1).sum().item())
        top5 += int((top5_idx == y.unsqueeze(1)).any(dim=1).sum().item())

    return {
        "loss": total_loss / n,
        "top1": top1 / n,
        "top3": top3 / n,
        "top5": top5 / n,
    }


def train_stage(
    model: TalPolicyNet,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    device: torch.device,
    *,
    stage_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.02,
    sample_weights: np.ndarray | None = None,
    save_path: Path | None = None,
) -> dict[str, float]:
    n = len(train_data["moves"])
    steps_per_epoch = (n + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
    )

    best_val_loss = float("inf")
    best_metrics: dict[str, float] = {}
    rng = np.random.default_rng(42)

    print(
        f"\n=== {stage_name}: N={n:,}, epochs={epochs}, bs={batch_size}, "
        f"lr={lr:.1e}, device={device} ===",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n)
        running_loss = 0.0
        seen = 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            x_np = unpack_bitboards(train_data["boards"][idx])
            x = torch.from_numpy(x_np).to(device)
            y_move = torch.from_numpy(train_data["moves"][idx]).to(device)
            y_val = torch.from_numpy(train_data["outcomes"][idx]).to(device)
            y_aggr = torch.from_numpy(train_data["aggr"][idx]).to(device)
            w = (
                torch.from_numpy(sample_weights[idx]).to(device)
                if sample_weights is not None
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            logits, pred_val, pred_aggr = model(x)
            ce_per = F.cross_entropy(
                logits,
                y_move,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            policy_loss = (ce_per * w).mean() if w is not None else ce_per.mean()
            val_loss = F.mse_loss(pred_val, y_val)
            aggr_loss = F.binary_cross_entropy_with_logits(pred_aggr, y_aggr)
            loss = policy_loss + 0.15 * val_loss + 0.10 * aggr_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            bs_actual = len(idx)
            running_loss += float(policy_loss.item()) * bs_actual
            seen += bs_actual

        if device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        val_m = evaluate(model, val_data, device, batch_size=1024)
        train_loss = running_loss / seen

        marker = ""
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_metrics = dict(val_m)
            if save_path is not None:
                torch.save(
                    {
                        "config": model.config,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "val_metrics": best_metrics,
                    },
                    save_path,
                )
            marker = " *saved*"

        print(
            f"  Epoch {epoch:02d}/{epochs} ({dt:4.1f}s, {seen/dt:5.0f} pos/s) | "
            f"train_ce={train_loss:.3f} | "
            f"tal_val_ce={val_m['loss']:.3f} | "
            f"top1={val_m['top1']*100:5.2f}% top3={val_m['top3']*100:5.2f}% top5={val_m['top5']*100:5.2f}%"
            f"{marker}",
            flush=True,
        )

    return best_metrics


def main() -> None:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    # Use 320k sampled attacking-GM moves for fast, balanced Stage-1 pretraining
    pretrain_data = load_npz(DATA_DIR / "pretrain_attackers.npz", max_n=320_000, seed=42)
    tal_train = load_npz(DATA_DIR / "tal_train.npz")
    tal_val = load_npz(DATA_DIR / "tal_val.npz")
    tal_test = load_npz(DATA_DIR / "tal_test.npz")

    model = TalPolicyNet(channels=64, num_blocks=6, head_dim=48, se_every=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TalPolicyNet initialized: {n_params:,} parameters on {device}", flush=True)

    # Stage 1: Attacking-GM Pretraining (~2.5 minutes on M4)
    pre_path = MODELS_DIR / "tal_policy_pretrained.pt"
    pre_metrics = train_stage(
        model,
        pretrain_data,
        tal_val,
        device,
        stage_name="Stage 1: Attacking-GM Pretrain",
        epochs=4,
        batch_size=1024,
        lr=4.0e-3,
        weight_decay=1e-4,
        label_smoothing=0.02,
        save_path=pre_path,
    )

    ckpt = torch.load(pre_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    # Stage 2: Pure Mikhail Tal Fine-Tuning (~1.5 minutes on M4)
    tal_weights = np.ones(len(tal_train["moves"]), dtype=np.float32)
    tal_weights += 0.20 * (tal_train["outcomes"] > 0).astype(np.float32)
    tal_weights += 0.10 * tal_train["aggr"]
    tal_weights /= tal_weights.mean()

    ft_path = MODELS_DIR / "tal_policy.pt"
    ft_metrics = train_stage(
        model,
        tal_train,
        tal_val,
        device,
        stage_name="Stage 2: Mikhail Tal Fine-Tune",
        epochs=4,
        batch_size=512,
        lr=2.0e-4,
        weight_decay=1e-3,
        label_smoothing=0.0,
        sample_weights=tal_weights,
        save_path=ft_path,
    )

    best_ckpt = torch.load(ft_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = evaluate(model, tal_test, device, batch_size=1024)
    export_numpy_weights(model, str(MODELS_DIR / "tal_policy_np.npz"))

    total_time = time.perf_counter() - t_start
    summary = {
        "params": n_params,
        "total_train_seconds": round(total_time, 1),
        "stage1_val": pre_metrics,
        "stage2_val": ft_metrics,
        "tal_test": test_metrics,
    }
    (MODELS_DIR / "policy_train_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Training Complete ===", flush=True)
    print(f"Total time: {total_time:.1f}s", flush=True)
    print(
        f"Unseen Tal TEST: ce={test_metrics['loss']:.3f} | "
        f"top1={test_metrics['top1']*100:.2f}% | "
        f"top3={test_metrics['top3']*100:.2f}% | "
        f"top5={test_metrics['top5']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()

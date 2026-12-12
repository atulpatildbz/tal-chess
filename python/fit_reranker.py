"""Calibrate the Hybrid Stockfish + TalPolicyNet + Tactics Reranker on Mikhail Tal's games.

Runs Stockfish 18 MultiPV=8 in parallel across Apple M4 CPU cores on sampled Tal
middlegame positions (fit split from tal_train_samples, validated on tal_val_samples),
computes TalPolicyNet probabilities and tactical/sacrifice/sharpness features, and fits
an L2-regularized multinomial softmax reranker maximizing exact agreement with Tal.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
from scipy.optimize import minimize

from tal.encoding import encode_board_bitboards, encode_move, unpack_bitboards
from tal.model import load_policy_checkpoint
from tal.tactics import (
    FEATURE_NAMES,
    compute_opponent_difficulty,
    extract_candidate_features,
    features_to_vector,
    king_zone_attackers,
    score_to_cp,
)

DATA_DIR = Path("tal/data/processed")
MODELS_DIR = Path("tal/models")
STOCKFISH_BIN = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"


def _analyze_chunk(args: tuple[list[list], int, int]) -> list[dict]:
    """Worker: run Stockfish MultiPV=8 + shallow opponent difficulty on a chunk of Tal samples."""
    samples, multipv, depth = args
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
    engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    out: list[dict] = []

    try:
        for fen, tal_uci, ply, outcome in samples:
            board = chess.Board(fen)
            tal_move = chess.Move.from_uci(tal_uci)
            if not board.is_legal(tal_move) or board.legal_moves.count() <= 1:
                continue

            infos = engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
                multipv=multipv,
            )
            if not isinstance(infos, list) or not infos:
                continue

            turn = board.turn
            best_cp = score_to_cp(infos[0]["score"], turn)
            candidates = []
            tal_idx = -1
            k_atk_before = king_zone_attackers(board, turn)

            for rank, info in enumerate(infos):
                pv = info.get("pv") or []
                if not pv:
                    continue
                mv = pv[0]
                if mv == tal_move:
                    tal_idx = len(candidates)
                cp = score_to_cp(info["score"], turn)
                wdl_obj = info.get("wdl")
                if wdl_obj is not None:
                    w_pov = wdl_obj.pov(turn)
                    total_w = max(1, w_pov.wins + w_pov.draws + w_pov.losses)
                    wdl_tuple = (
                        w_pov.wins / total_w,
                        w_pov.draws / total_w,
                        w_pov.losses / total_w,
                    )
                else:
                    # Fallback logistic approximation
                    wp = 1.0 / (1.0 + math.exp(-cp / 180.0))
                    wdl_tuple = (wp, 0.0, 1.0 - wp)

                # Compute opponent difficulty for top 4 non-blunder candidates
                opp_diff = 0.0
                if rank < 4 and (best_cp - cp) <= 150:
                    b_after = board.copy(stack=False)
                    b_after.push(mv)
                    opp_diff = compute_opponent_difficulty(engine, b_after, depth=6)

                candidates.append(
                    {
                        "uci": mv.uci(),
                        "rank": rank,
                        "cp": cp,
                        "best_cp": best_cp,
                        "wdl": wdl_tuple,
                        "pv_uci": [m.uci() for m in pv[:4]],
                        "opp_difficulty": opp_diff,
                    }
                )

            if tal_idx >= 0 and len(candidates) >= 2:
                out.append(
                    {
                        "fen": fen,
                        "tal_uci": tal_uci,
                        "tal_idx": tal_idx,
                        "ply": ply,
                        "outcome": outcome,
                        "k_atk_before": k_atk_before,
                        "candidates": candidates,
                    }
                )
    finally:
        engine.quit()

    return out


def collect_multipv_records(
    samples: list[list],
    max_n: int,
    multipv: int = 8,
    depth: int = 11,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    if len(samples) > max_n:
        idx = rng.choice(len(samples), size=max_n, replace=False)
        chosen = [samples[i] for i in idx]
    else:
        chosen = list(samples)

    workers = min(os.cpu_count() or 4, 8)
    chunk_size = max(1, (len(chosen) + workers * 2 - 1) // (workers * 2))
    chunks = [(chosen[i : i + chunk_size], multipv, depth) for i in range(0, len(chosen), chunk_size)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_analyze_chunk, chunks))
    records = [rec for part in parts for rec in part]
    return records


@torch.no_grad()
def attach_features(records: list[dict], model_path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_policy_checkpoint(str(model_path), device=device)

    # Batch-encode all boards for ultra-fast GPU policy scoring
    boards = [chess.Board(r["fen"]) for r in records]
    bitboards = np.stack([encode_board_bitboards(b) for b in boards], axis=0)

    all_logits = []
    bs = 512
    for i in range(0, len(boards), bs):
        x_np = unpack_bitboards(bitboards[i : i + bs])
        x = torch.from_numpy(x_np).to(device)
        logits, _, _ = model(x)
        all_logits.append(logits.float().cpu().numpy())
    logits_mat = np.concatenate(all_logits, axis=0)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for rec, board, row_logits in zip(records, boards, logits_mat):
        turn = board.turn
        # Softmax over all legal moves for accurate calibrated Tal probabilities
        legal_moves = list(board.legal_moves)
        legal_ids = [encode_move(m, turn) for m in legal_moves]
        legal_logits = row_logits[legal_ids]
        max_l = float(np.max(legal_logits))
        exp_l = np.exp(legal_logits - max_l)
        probs = exp_l / float(np.sum(exp_l))
        prob_map = {mv.uci(): float(p) for mv, p in zip(legal_moves, probs)}

        cand_vecs = []
        for c in rec["candidates"]:
            mv = chess.Move.from_uci(c["uci"])
            pv = [chess.Move.from_uci(u) for u in c["pv_uci"]]
            p_tal = max(prob_map.get(c["uci"], 1e-6), 1e-6)
            feats = extract_candidate_features(
                board,
                mv,
                rank=c["rank"],
                move_cp=c["cp"],
                best_cp=c["best_cp"],
                wdl_tuple=tuple(c["wdl"]),
                pv=pv,
                tal_prob=p_tal,
                tal_log_prob=math.log(p_tal),
                opp_difficulty=c["opp_difficulty"],
                king_atk_before=rec["k_atk_before"],
            )
            cand_vecs.append(features_to_vector(feats))

        X_list.append(np.array(cand_vecs, dtype=np.float64))
        y_list.append(rec["tal_idx"])

    return X_list, np.array(y_list, dtype=np.int64)


def fit_multinomial_reranker(
    X_train: list[np.ndarray],
    y_train: np.ndarray,
    l2_reg: float = 1e-2,
) -> np.ndarray:
    d = len(FEATURE_NAMES)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        total_loss = 0.0
        grad = np.zeros_like(w)
        n = len(X_train)
        for mat, target in zip(X_train, y_train):
            scores = mat @ w
            scores -= np.max(scores)
            exps = np.exp(scores)
            probs = exps / np.sum(exps)
            total_loss -= math.log(max(probs[target], 1e-12))
            probs[target] -= 1.0
            grad += probs @ mat
        total_loss = total_loss / n + 0.5 * l2_reg * float(np.dot(w, w))
        grad = grad / n + l2_reg * w
        return total_loss, grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(d, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
    )
    return res.x


def eval_reranker(X_list: list[np.ndarray], y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    sf_top1 = 0
    tal_policy_top1 = 0
    rerank_top1 = 0
    rerank_top2 = 0
    tal_logp_idx = FEATURE_NAMES.index("tal_log_prob")

    for mat, target in zip(X_list, y):
        if target == 0:
            sf_top1 += 1
        if int(np.argmax(mat[:, tal_logp_idx])) == target:
            tal_policy_top1 += 1
        scores = mat @ w
        order = np.argsort(-scores)
        if int(order[0]) == target:
            rerank_top1 += 1
        if target in order[:2]:
            rerank_top2 += 1

    n = len(y)
    return {
        "n": n,
        "stockfish_top1": sf_top1 / n,
        "tal_policy_top1": tal_policy_top1 / n,
        "hybrid_reranker_top1": rerank_top1 / n,
        "hybrid_reranker_top2": rerank_top2 / n,
    }


def main() -> None:
    t0 = time.perf_counter()
    policy_path = MODELS_DIR / "tal_policy.pt"
    if not policy_path.exists():
        raise FileNotFoundError(f"Missing {policy_path}. Run src.train_policy first.")

    train_samples = json.loads((DATA_DIR / "tal_train_samples.json").read_text())
    val_samples = json.loads((DATA_DIR / "tal_val_samples.json").read_text())

    print("Extracting Stockfish 18 MultiPV=8 candidate sets in parallel...")
    # Use 1,600 fit positions from tal_train + 800 validation positions from tal_val
    fit_records = collect_multipv_records(train_samples, max_n=1600, multipv=8, depth=11, seed=42)
    val_records = collect_multipv_records(val_samples, max_n=800, multipv=8, depth=11, seed=99)
    print(
        f"Collected MultiPV sets (Tal move in top-8): "
        f"fit={len(fit_records)}/1600, val={len(val_records)}/800 ({time.perf_counter() - t0:.1f}s)"
    )

    X_fit, y_fit = attach_features(fit_records, policy_path)
    X_val, y_val = attach_features(val_records, policy_path)

    # Tune L2 regularization on val
    best_w = None
    best_val_acc = -1.0
    best_reg = 1e-2
    for reg in (1e-3, 5e-3, 1e-2, 5e-2, 1e-1):
        w = fit_multinomial_reranker(X_fit, y_fit, l2_reg=reg)
        m = eval_reranker(X_val, y_val, w)
        if m["hybrid_reranker_top1"] > best_val_acc:
            best_val_acc = m["hybrid_reranker_top1"]
            best_w = w
            best_reg = reg

    assert best_w is not None
    fit_metrics = eval_reranker(X_fit, y_fit, best_w)
    val_metrics = eval_reranker(X_val, y_val, best_w)

    weights_dict = {name: round(float(val), 5) for name, val in zip(FEATURE_NAMES, best_w)}
    artifact = {
        "feature_names": FEATURE_NAMES,
        "weights": weights_dict,
        "l2_reg": best_reg,
        "fit_metrics": fit_metrics,
        "val_metrics": val_metrics,
    }
    out_path = MODELS_DIR / "tal_reranker.json"
    out_path.write_text(json.dumps(artifact, indent=2))

    print(f"\n=== Reranker Calibrated in {time.perf_counter() - t0:.1f}s (L2={best_reg}) ===")
    print(
        f"Tal VAL (n={val_metrics['n']}): "
        f"Stockfish#1={val_metrics['stockfish_top1']*100:.2f}% | "
        f"TalPolicyNet={val_metrics['tal_policy_top1']*100:.2f}% | "
        f"Hybrid TalEngine={val_metrics['hybrid_reranker_top1']*100:.2f}% "
        f"(Top-2={val_metrics['hybrid_reranker_top2']*100:.2f}%)"
    )
    print("Learned weights:")
    for k, v in weights_dict.items():
        print(f"  {k:20s}: {v:+.4f}")


if __name__ == "__main__":
    main()

"""Empirical evaluation of TalEngine:

1. Unseen Mikhail Tal Test Set (tal_test_samples.json):
   Compares Top-1 / Top-2 agreement with Mikhail Tal's actual played moves across:
     - Stockfish 18 #1
     - TalPolicyNet (pure neural)
     - TalEngine (Hybrid Stockfish + TalPolicyNet + Tactical Reranker)

2. Live Head-to-Head Match (TalEngine vs. Stockfish 18 at equal search depth):
   Plays a 12-game opening-suite match (6 sharp/classical openings x both colors)
   measuring BOTH playing strength (W/D/L) AND concrete Mikhail Tal style metrics:
     - Sacrifice rate per game
     - King-zone attack rate
     - Checks per game
     - Queen-trade avoidance rate
     - Opponent-difficulty sharpness
   Saves full match PGN to data/tal_vs_stockfish.pgn.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from tal.fit_reranker import attach_features, collect_multipv_records, eval_reranker
from tal.tactics import FEATURE_NAMES, detect_pv_sacrifice, king_zone_attackers, score_to_cp
from tal.engine import TalEngine

DATA_DIR = Path("tal/data/processed")
MODELS_DIR = Path("tal/models")
STOCKFISH_BIN = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"

# 6 classic Mikhail Tal battleground openings (played from both colors)
TEST_OPENINGS = [
    ("Sicilian Najdorf", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("King's Indian", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8"]),
    ("Ruy Lopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"]),
    ("Modern Benoni", ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6", "b1c3", "e6d5", "c4d5", "d7d6"]),
    ("French Winawer", ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4", "e4e5", "c7c5", "a2a3", "b4c3"]),
    ("Caro-Kann Classical", ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g3", "f5g6"]),
]


def run_unseen_tal_agreement(max_n: int = 500) -> dict:
    t0 = time.perf_counter()
    test_samples = json.loads((DATA_DIR / "tal_test_samples.json").read_text())
    reranker = json.loads((MODELS_DIR / "tal_reranker.json").read_text())
    w = np.array([reranker["weights"][k] for k in FEATURE_NAMES], dtype=np.float64)

    records = collect_multipv_records(test_samples, max_n=max_n, multipv=8, depth=11, seed=2026)
    X_test, y_test = attach_features(records, MODELS_DIR / "tal_policy.pt")
    metrics = eval_reranker(X_test, y_test, w)
    metrics["sampled_positions"] = max_n
    metrics["tal_in_top8_rate"] = len(records) / max_n
    metrics["seconds"] = round(time.perf_counter() - t0, 1)
    return metrics


def run_style_match(depth: int = 9, tal_style: int = 85, max_eval_loss_cp: int = 90) -> dict:
    t0 = time.perf_counter()
    tal_eng = TalEngine(
        models_dir=MODELS_DIR,
        tal_style=tal_style,
        max_eval_loss_cp=max_eval_loss_cp,
        use_book=False,  # Test pure middlegame play from shared opening positions
        multipv=6,
        threads=2,
        use_opp_difficulty=True,
        seed=7,
    )
    sf_opp = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
    sf_opp.configure({"Threads": 2, "Hash": 64})

    stats = {
        "tal": {"moves": 0, "checks": 0, "sacrifices": 0, "king_atk_moves": 0, "queen_trades": 0, "forward_moves": 0},
        "sf": {"moves": 0, "checks": 0, "sacrifices": 0, "king_atk_moves": 0, "queen_trades": 0, "forward_moves": 0},
    }
    wins = draws = losses = 0
    pgn_games: list[str] = []

    try:
        for opening_name, uci_line in TEST_OPENINGS:
            for tal_is_white in (True, False):
                board = chess.Board()
                for u in uci_line:
                    board.push(chess.Move.from_uci(u))

                game = chess.pgn.Game()
                game.headers["Event"] = f"TalEngine vs Stockfish 18 ({opening_name})"
                game.headers["White"] = "TalEngine" if tal_is_white else "Stockfish18"
                game.headers["Black"] = "Stockfish18" if tal_is_white else "TalEngine"
                node = game
                b_track = chess.Board()
                for u in uci_line:
                    mv = chess.Move.from_uci(u)
                    node = node.add_variation(mv)
                    b_track.push(mv)

                ply_count = 0
                while not board.is_game_over() and ply_count < 160:
                    turn = board.turn
                    is_tal_turn = (turn == chess.WHITE and tal_is_white) or (
                        turn == chess.BLACK and not tal_is_white
                    )
                    side_key = "tal" if is_tal_turn else "sf"
                    k_before = king_zone_attackers(board, turn)

                    if is_tal_turn:
                        decision = tal_eng.choose_move(board, depth=depth, deterministic=True)
                        mv = decision.move
                        pv_for_sac = [mv]
                        if decision.candidates:
                            chosen_c = next((c for c in decision.candidates if c.uci == mv.uci()), None)
                            is_sac = (chosen_c.material_sac >= 0.3) if chosen_c else False
                        else:
                            is_sac = False
                    else:
                        info = sf_opp.analyse(board, chess.engine.Limit(depth=depth))
                        pv = info.get("pv") or []
                        mv = pv[0]
                        is_sac = detect_pv_sacrifice(board, pv[:4], turn) >= 0.3

                    # Record style metrics
                    s = stats[side_key]
                    s["moves"] += 1
                    if board.gives_check(mv):
                        s["checks"] += 1
                    if is_sac:
                        s["sacrifices"] += 1
                    cap = board.piece_at(mv.to_square)
                    moved = board.piece_at(mv.from_square)
                    if cap and moved and cap.piece_type == chess.QUEEN and moved.piece_type == chess.QUEEN:
                        s["queen_trades"] += 1
                    f_r = chess.square_rank(mv.from_square)
                    t_r = chess.square_rank(mv.to_square)
                    if turn == chess.BLACK:
                        f_r, t_r = 7 - f_r, 7 - t_r
                    if moved and moved.piece_type != chess.KING and t_r > f_r and t_r >= 4:
                        s["forward_moves"] += 1

                    board.push(mv)
                    k_after = king_zone_attackers(board, turn)
                    if k_after - k_before >= 0.8:
                        s["king_atk_moves"] += 1

                    node = node.add_variation(mv)
                    ply_count += 1

                outcome = board.outcome()
                if outcome is None:
                    res_str = "1/2-1/2"
                    draws += 1
                else:
                    res_str = outcome.result()
                    if res_str == "1/2-1/2":
                        draws += 1
                    elif (res_str == "1-0" and tal_is_white) or (res_str == "0-1" and not tal_is_white):
                        wins += 1
                    else:
                        losses += 1

                game.headers["Result"] = res_str
                pgn_games.append(str(game))
                print(
                    f"  Game {len(pgn_games):2d}/12 | {opening_name:19s} | "
                    f"Tal={'W' if tal_is_white else 'B'} | {res_str:7s} ({ply_count} plies)",
                    flush=True,
                )
    finally:
        tal_eng.close()
        sf_opp.quit()

    Path("tal/data/tal_vs_stockfish.pgn").write_text("\n\n".join(pgn_games) + "\n")

    def rate(side: str, key: str) -> float:
        return round(100.0 * stats[side][key] / max(1, stats[side]["moves"]), 2)

    return {
        "games": len(pgn_games),
        "depth": depth,
        "tal_score": {"wins": wins, "draws": draws, "losses": losses},
        "tal_rates_pct": {
            "sacrifices": rate("tal", "sacrifices"),
            "king_attacks": rate("tal", "king_atk_moves"),
            "checks": rate("tal", "checks"),
            "forward_pushes": rate("tal", "forward_moves"),
            "queen_trades": rate("tal", "queen_trades"),
        },
        "sf_rates_pct": {
            "sacrifices": rate("sf", "sacrifices"),
            "king_attacks": rate("sf", "king_atk_moves"),
            "checks": rate("sf", "checks"),
            "forward_pushes": rate("sf", "forward_moves"),
            "queen_trades": rate("sf", "queen_trades"),
        },
        "raw_counts": stats,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    print("=== Benchmark 1: Unseen Mikhail Tal Test Games (Agreement) ===", flush=True)
    agree = run_unseen_tal_agreement(max_n=500)
    print(
        f"Unseen Tal TEST (n={agree['n']}/{agree['sampled_positions']} in SF top-8, {agree['seconds']}s):\n"
        f"  Stockfish 18 #1 : {agree['stockfish_top1']*100:.2f}%\n"
        f"  TalPolicyNet    : {agree['tal_policy_top1']*100:.2f}%\n"
        f"  Hybrid TalEngine: {agree['hybrid_reranker_top1']*100:.2f}% "
        f"(Top-2: {agree['hybrid_reranker_top2']*100:.2f}%)\n",
        flush=True,
    )

    print("=== Benchmark 2: Live 12-Game Match (TalEngine vs. Stockfish 18, depth=9) ===", flush=True)
    match = run_style_match(depth=9, tal_style=85, max_eval_loss_cp=90)
    print(
        f"\nMatch Score (TalEngine vs SF18): "
        f"+{match['tal_score']['wins']} ={match['tal_score']['draws']} -{match['tal_score']['losses']} "
        f"({match['seconds']}s)"
    )
    print("Style Metrics (% of moves):")
    for metric in ("sacrifices", "king_attacks", "checks", "forward_pushes", "queen_trades"):
        print(
            f"  {metric:15s}: TalEngine={match['tal_rates_pct'][metric]:5.2f}%  vs  "
            f"Stockfish18={match['sf_rates_pct'][metric]:5.2f}%"
        )

    out = {"unseen_tal_agreement": agree, "live_match": match}
    (MODELS_DIR / "benchmark_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved benchmark_results.json and data/tal_vs_stockfish.pgn")


if __name__ == "__main__":
    main()

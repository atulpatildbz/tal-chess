"""Parallel PGN parser, Tal Opening Book builder, and bitboard dataset generator.

- Splits Tal.pgn strictly at the game level (80% train / 10% val / 10% test) so no
  positions leak into validation or testing.
- Builds Tal's opening book strictly from tal_train games (first 18 plies).
- Extracts bitboard-packed positions from 6 attacking GMs (Kasparov, Shirov,
  Morozevich, Alekhine, Topalov, Bronstein) for fast Stage-1 pretraining, plus
  pure Mikhail Tal splits for Stage-2 fine-tuning and evaluation.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from tal.encoding import NUM_PLANES, encode_board_bitboards, encode_move, is_aggressive_move

DATA_DIR = Path("tal/data")
OUT_DIR = Path("tal/data/processed")
MODELS_DIR = Path("tal/models")

# Featured player surname patterns for each PGN file
PRETRAIN_PLAYERS = {
    "Shirov.pgn": "shirov",
    "Topalov.pgn": "topalov",
    "Morozevich.pgn": "morozevich",
    "Kasparov.pgn": "kasparov",
    "Bronstein.pgn": "bronstein",
    "Alekhine.pgn": "alekhine",
}

BOOK_MAX_PLY = 18


def split_pgn_into_raw_games(pgn_path: Path) -> list[str]:
    """Split a PGN file quickly into raw game text chunks."""
    text = pgn_path.read_text(encoding="latin-1", errors="ignore")
    # Split before each [Event tag at start of line
    parts = re.split(r"(?m)(?=^\[Event\s)", text)
    return [p.strip() for p in parts if p.strip() and "[Event " in p]


def _parse_outcome_for_side(result: str, side: chess.Color) -> int:
    if result == "1-0":
        return 1 if side == chess.WHITE else -1
    if result == "0-1":
        return 1 if side == chess.BLACK else -1
    return 0


def _process_game_chunk(args: tuple[list[str], str, bool]) -> dict:
    """Worker: extract bitboards, moves, outcomes, aggression flags, and optional book/FEN samples."""
    raw_games, target_surname, collect_extras = args
    boards_list: list[np.ndarray] = []
    moves_list: list[int] = []
    outcomes_list: list[int] = []
    aggr_list: list[int] = []
    # Book entries: fen_key -> {uci: [count, wins, draws, losses]}
    book_stats: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    # Eval positions for reranker/benchmark: (fen, move_uci, ply, outcome)
    sample_positions: list[tuple[str, str, int, int]] = []

    target_lower = target_surname.lower()
    games_parsed = 0

    for raw in raw_games:
        try:
            game = chess.pgn.read_game(io.StringIO(raw))
            if game is None:
                continue
        except Exception:
            continue

        white = game.headers.get("White", "").lower()
        black = game.headers.get("Black", "").lower()
        result = game.headers.get("Result", "*")
        if result not in ("1-0", "0-1", "1/2-1/2"):
            continue

        play_white = target_lower in white
        play_black = target_lower in black
        if not (play_white or play_black):
            continue
        if play_white and play_black:
            continue

        target_color = chess.WHITE if play_white else chess.BLACK
        outcome = _parse_outcome_for_side(result, target_color)
        games_parsed += 1

        board = game.board()
        ply = 0
        for move in game.mainline_moves():
            if board.turn == target_color:
                if collect_extras and ply < BOOK_MAX_PLY:
                    # Canonical FEN without halfmove/fullmove counters
                    fen_key = " ".join(board.fen().split(" ")[:4])
                    entry = book_stats[fen_key][move.uci()]
                    entry[0] += 1
                    if outcome == 1:
                        entry[1] += 1
                    elif outcome == 0:
                        entry[2] += 1
                    else:
                        entry[3] += 1

                # Skip first 4 plies for neural training (opening book handles those)
                if ply >= 4:
                    boards_list.append(encode_board_bitboards(board))
                    moves_list.append(encode_move(move, board.turn))
                    outcomes_list.append(outcome)
                    aggr_list.append(is_aggressive_move(board, move))

                    if collect_extras and 10 <= ply <= 65:
                        sample_positions.append((board.fen(), move.uci(), ply, outcome))

            board.push(move)
            ply += 1

    if boards_list:
        boards_arr = np.stack(boards_list, axis=0)
    else:
        boards_arr = np.zeros((0, NUM_PLANES), dtype=np.uint64)

    return {
        "boards": boards_arr,
        "moves": np.array(moves_list, dtype=np.uint16),
        "outcomes": np.array(outcomes_list, dtype=np.int8),
        "aggr": np.array(aggr_list, dtype=np.uint8),
        "book": {k: dict(v) for k, v in book_stats.items()},
        "samples": sample_positions,
        "games": games_parsed,
    }


def process_games_parallel(
    raw_games: list[str],
    target_surname: str,
    collect_extras: bool = False,
    num_workers: int | None = None,
) -> dict:
    if not raw_games:
        return {
            "boards": np.zeros((0, NUM_PLANES), dtype=np.uint64),
            "moves": np.zeros((0,), dtype=np.uint16),
            "outcomes": np.zeros((0,), dtype=np.int8),
            "aggr": np.zeros((0,), dtype=np.uint8),
            "book": {},
            "samples": [],
            "games": 0,
        }
    workers = num_workers or min(os.cpu_count() or 4, 10)
    chunk_size = max(1, (len(raw_games) + workers * 4 - 1) // (workers * 4))
    chunks = [
        (raw_games[i : i + chunk_size], target_surname, collect_extras)
        for i in range(0, len(raw_games), chunk_size)
    ]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_game_chunk, chunks))

    boards = np.concatenate([r["boards"] for r in results], axis=0)
    moves = np.concatenate([r["moves"] for r in results], axis=0)
    outcomes = np.concatenate([r["outcomes"] for r in results], axis=0)
    aggr = np.concatenate([r["aggr"] for r in results], axis=0)
    games = sum(r["games"] for r in results)

    merged_book: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    samples: list[tuple[str, str, int, int]] = []
    if collect_extras:
        for r in results:
            samples.extend(r["samples"])
            for fen_key, move_map in r["book"].items():
                for uci, stats in move_map.items():
                    dst = merged_book[fen_key][uci]
                    for idx in range(4):
                        dst[idx] += stats[idx]

    return {
        "boards": boards,
        "moves": moves,
        "outcomes": outcomes,
        "aggr": aggr,
        "book": {k: dict(v) for k, v in merged_book.items()},
        "samples": samples,
        "games": games,
    }


def save_split(path: Path, data: dict) -> None:
    np.savez(
        path,
        boards=data["boards"],
        moves=data["moves"],
        outcomes=data["outcomes"],
        aggr=data["aggr"],
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Split Tal.pgn deterministically at the game level (80/10/10)
    tal_games = split_pgn_into_raw_games(DATA_DIR / "Tal.pgn")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tal_games))
    tal_games = [tal_games[i] for i in perm]

    n_total = len(tal_games)
    n_train = int(0.80 * n_total)
    n_val = int(0.10 * n_total)
    tal_train_raw = tal_games[:n_train]
    tal_val_raw = tal_games[n_train : n_train + n_val]
    tal_test_raw = tal_games[n_train + n_val :]

    print(f"Tal games: total={n_total} | train={len(tal_train_raw)}, val={len(tal_val_raw)}, test={len(tal_test_raw)}")

    tal_train = process_games_parallel(tal_train_raw, "tal", collect_extras=True)
    tal_val = process_games_parallel(tal_val_raw, "tal", collect_extras=True)
    tal_test = process_games_parallel(tal_test_raw, "tal", collect_extras=True)

    save_split(OUT_DIR / "tal_train.npz", tal_train)
    save_split(OUT_DIR / "tal_val.npz", tal_val)
    save_split(OUT_DIR / "tal_test.npz", tal_test)

    # Build Tal Opening Book from tal_train (keep positions seen >= 2 times, or >= 1 for ply <= 10)
    book_out: dict[str, list[dict]] = {}
    for fen_key, move_map in tal_train["book"].items():
        total_n = sum(v[0] for v in move_map.values())
        if total_n < 2:
            continue
        entries = []
        for uci, (cnt, w, d, l) in sorted(move_map.items(), key=lambda x: -x[1][0]):
            score_rate = (w + 0.5 * d) / max(1, cnt)
            entries.append({"uci": uci, "count": cnt, "score": round(score_rate, 3), "w": w, "d": d, "l": l})
        book_out[fen_key] = entries

    (MODELS_DIR / "tal_opening_book.json").write_text(json.dumps(book_out))
    print(f"Saved Tal opening book: {len(book_out)} positions")

    # Save val & test middlegame sample positions for reranker calibration and benchmarking
    (OUT_DIR / "tal_val_samples.json").write_text(json.dumps(tal_val["samples"]))
    (OUT_DIR / "tal_test_samples.json").write_text(json.dumps(tal_test["samples"]))
    # Also save a random subset of tal_train samples for reranker fitting (separate from val/test!)
    train_samples = tal_train["samples"]
    rng2 = np.random.default_rng(123)
    idx = rng2.choice(len(train_samples), size=min(6000, len(train_samples)), replace=False)
    (OUT_DIR / "tal_train_samples.json").write_text(json.dumps([train_samples[i] for i in idx]))

    print(
        f"Tal positions: train={len(tal_train['moves'])}, "
        f"val={len(tal_val['moves'])}, test={len(tal_test['moves'])}"
    )

    # 2. Process attacking GM pretraining corpora
    pre_boards, pre_moves, pre_outcomes, pre_aggr = [], [], [], []
    total_pre_games = 0
    for filename, surname in PRETRAIN_PLAYERS.items():
        pgn_path = DATA_DIR / filename
        if not pgn_path.exists():
            continue
        raw = split_pgn_into_raw_games(pgn_path)
        res = process_games_parallel(raw, surname, collect_extras=False)
        pre_boards.append(res["boards"])
        pre_moves.append(res["moves"])
        pre_outcomes.append(res["outcomes"])
        pre_aggr.append(res["aggr"])
        total_pre_games += res["games"]
        print(f"  Pretrain {surname:11s}: {res['games']:4d} games, {len(res['moves']):7d} moves")

    pretrain_data = {
        "boards": np.concatenate(pre_boards, axis=0),
        "moves": np.concatenate(pre_moves, axis=0),
        "outcomes": np.concatenate(pre_outcomes, axis=0),
        "aggr": np.concatenate(pre_aggr, axis=0),
    }
    save_split(OUT_DIR / "pretrain_attackers.npz", pretrain_data)
    dt = time.perf_counter() - t0
    print(
        f"Pretrain total: {total_pre_games} games, {len(pretrain_data['moves'])} moves | "
        f"Completed in {dt:.1f}s"
    )


if __name__ == "__main__":
    main()

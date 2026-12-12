"""Deterministic tactical, sacrifice, king-attack, and opponent-sharpness features.

All chess facts are computed deterministically via python-chess and Stockfish MultiPV.
"""

from __future__ import annotations

import chess
import chess.engine

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.2,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

FEATURE_NAMES = [
    "eval_loss_pawns",
    "is_sf_best",
    "sf_rank_inv",
    "wdl_win",
    "wdl_sharpness",
    "tal_log_prob",
    "tal_prob",
    "is_check",
    "is_capture",
    "material_sac",
    "king_attack_delta",
    "piece_forward",
    "is_queen_trade",
    "creates_threat",
    "opp_difficulty",
]


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """Convert PovScore to centipawns from `turn`'s perspective (mates clamped to +/-10000)."""
    pov = score.pov(turn)
    if pov.is_mate():
        m = pov.mate()
        assert m is not None
        return (10000 - min(abs(m), 50) * 50) * (1 if m > 0 else -1)
    cp = pov.score()
    return int(cp) if cp is not None else 0


def material_balance(board: chess.Board, color: chess.Color) -> float:
    total = 0.0
    for pt, val in PIECE_VALUES.items():
        if val == 0.0:
            continue
        total += val * (
            chess.popcount(board.pieces_mask(pt, color))
            - chess.popcount(board.pieces_mask(pt, not color))
        )
    return total


def king_zone_attackers(board: chess.Board, attacker_color: chess.Color) -> float:
    """Weighted count of non-king pieces attacking the enemy king's 3x3 ring."""
    opp_king = board.king(not attacker_color)
    if opp_king is None:
        return 0.0
    ring_mask = chess.BB_KING_ATTACKS[opp_king] | chess.BB_SQUARES[opp_king]
    score = 0.0
    for pt, weight in (
        (chess.PAWN, 0.5),
        (chess.KNIGHT, 1.2),
        (chess.BISHOP, 1.2),
        (chess.ROOK, 1.5),
        (chess.QUEEN, 2.2),
    ):
        bb = board.pieces_mask(pt, attacker_color)
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            atk = board.attacks_mask(sq) & ring_mask
            if atk:
                score += weight * (1.0 + 0.25 * (chess.popcount(atk) - 1))
            bb ^= lsb
    return score


def detect_pv_sacrifice(
    board: chess.Board,
    pv: list[chess.Move],
    turn: chess.Color,
) -> float:
    """Detect real material sacrifices along the first 2-4 plies of Stockfish's PV."""
    if not pv:
        return 0.0
    mat0 = material_balance(board, turn)
    b = board.copy(stack=False)
    min_delta = 0.0
    max_plies = min(len(pv), 4)
    for ply_idx in range(max_plies):
        mv = pv[ply_idx]
        if not b.is_legal(mv):
            break
        b.push(mv)
        if ply_idx in (1, 3):
            delta = material_balance(b, turn) - mat0
            if delta < min_delta:
                min_delta = delta
    if max_plies == 1:
        mv = pv[0]
        if b.is_attacked_by(not turn, mv.to_square):
            moved_piece = b.piece_at(mv.to_square)
            if moved_piece and PIECE_VALUES[moved_piece.piece_type] >= 3.0:
                if not b.is_attacked_by(turn, mv.to_square):
                    min_delta = -PIECE_VALUES[moved_piece.piece_type]

    if min_delta <= -0.9:
        return min(-min_delta, 6.0) / 3.0
    return 0.0


def compute_opponent_difficulty(
    engine: chess.engine.SimpleEngine,
    board_after: chess.Board,
    depth: int = 7,
) -> float:
    """Measure 'Deep Dark Forest' sharpness: gap between opponent's best & 2nd-best reply."""
    if board_after.is_game_over():
        return 0.0
    n_legal = board_after.legal_moves.count()
    if n_legal <= 2:
        return 0.0
    try:
        infos = engine.analyse(
            board_after,
            chess.engine.Limit(depth=depth),
            multipv=2,
        )
    except Exception:
        return 0.0
    if not isinstance(infos, list) or len(infos) < 2:
        return 0.0
    opp_turn = board_after.turn
    cp1 = score_to_cp(infos[0]["score"], opp_turn)
    cp2 = score_to_cp(infos[1]["score"], opp_turn)
    gap_pawns = max(0.0, (cp1 - cp2) / 100.0)
    return min(gap_pawns, 4.0) / 2.0


def extract_candidate_features(
    board: chess.Board,
    move: chess.Move,
    *,
    rank: int,
    move_cp: int,
    best_cp: int,
    wdl_tuple: tuple[float, float, float],
    pv: list[chess.Move],
    tal_prob: float,
    tal_log_prob: float,
    opp_difficulty: float = 0.0,
    king_atk_before: float | None = None,
) -> dict[str, float]:
    """Compute the 15-feature Tal vector for one Stockfish MultiPV candidate move."""
    turn = board.turn
    opp = not turn

    eval_loss_pawns = max(0.0, min(5.0, (best_cp - move_cp) / 100.0))
    win_p, _draw_p, loss_p = wdl_tuple
    wdl_sharpness = min(win_p, loss_p) * 2.0

    is_check = 1.0 if board.gives_check(move) else 0.0
    is_capture = 1.0 if board.is_capture(move) else 0.0
    moved_piece = board.piece_at(move.from_square)
    captured_piece = board.piece_at(move.to_square)

    is_queen_trade = 0.0
    if captured_piece is not None and captured_piece.piece_type == chess.QUEEN:
        if moved_piece is not None and moved_piece.piece_type == chess.QUEEN:
            is_queen_trade = 1.0

    f_rank = chess.square_rank(move.from_square)
    t_rank = chess.square_rank(move.to_square)
    if turn == chess.BLACK:
        f_rank = 7 - f_rank
        t_rank = 7 - t_rank
    piece_forward = 0.0
    if moved_piece is not None and moved_piece.piece_type != chess.KING:
        if t_rank > f_rank and t_rank >= 4:
            piece_forward = 1.0

    if king_atk_before is None:
        king_atk_before = king_zone_attackers(board, turn)

    b_after = board.copy(stack=False)
    b_after.push(move)
    king_atk_after = king_zone_attackers(b_after, turn)
    king_attack_delta = max(-2.0, min(4.0, (king_atk_after - king_atk_before) / 2.0))

    creates_threat = 0.0
    moved_val = PIECE_VALUES[moved_piece.piece_type] if moved_piece else 1.0
    new_atks = b_after.attacks_mask(move.to_square) & b_after.occupied_co[opp]
    while new_atks:
        lsb = new_atks & -new_atks
        sq = lsb.bit_length() - 1
        target = b_after.piece_at(sq)
        if target is not None and target.piece_type != chess.KING:
            t_val = PIECE_VALUES[target.piece_type]
            if t_val > moved_val or not b_after.is_attacked_by(opp, sq):
                creates_threat = 1.0
                break
        new_atks ^= lsb

    material_sac = detect_pv_sacrifice(board, pv, turn)

    return {
        "eval_loss_pawns": eval_loss_pawns,
        "is_sf_best": 1.0 if rank == 0 else 0.0,
        "sf_rank_inv": 1.0 / (rank + 1),
        "wdl_win": win_p,
        "wdl_sharpness": wdl_sharpness,
        "tal_log_prob": tal_log_prob,
        "tal_prob": tal_prob,
        "is_check": is_check,
        "is_capture": is_capture,
        "material_sac": material_sac,
        "king_attack_delta": king_attack_delta,
        "piece_forward": piece_forward,
        "is_queen_trade": is_queen_trade,
        "creates_threat": creates_threat,
        "opp_difficulty": opp_difficulty,
    }


def features_to_vector(feat_dict: dict[str, float]) -> list[float]:
    return [feat_dict[name] for name in FEATURE_NAMES]

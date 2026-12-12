"""Ultra-fast bitboard-packed board & move encoding for TalPolicyNet.

Every position is canonicalized to the side-to-move's perspective (if Black to move,
vertically flipped via rank -> 7 - rank and colors swapped) so White and Black share
exact spatial symmetry.

Each board is stored as 19 uint64 bitboards (152 bytes/position):
  0..5:   Own pieces      (P, N, B, R, Q, K)
  6..11:  Opponent pieces (P, N, B, R, Q, K)
  12..15: Castling rights (own K, own Q, opp K, opp Q) - full 64-bit planes
  16:     En passant target square
  17:     Own attacked squares
  18:     Opponent attacked squares
"""

from __future__ import annotations

import chess
import numpy as np

NUM_PLANES = 19
FULL_BB = np.uint64(0xFFFFFFFFFFFFFFFF)
PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def _attack_mask(board: chess.Board, color: chess.Color) -> int:
    mask = 0
    occ = board.occupied_co[color]
    while occ:
        lsb = occ & -occ
        sq = lsb.bit_length() - 1
        mask |= board.attacks_mask(sq)
        occ ^= lsb
    return mask


def encode_board_bitboards(board: chess.Board) -> np.ndarray:
    """Encode a chess.Board into shape (19,) uint64 bitboards (side-to-move canonical)."""
    bb = np.zeros(NUM_PLANES, dtype=np.uint64)
    own = board.turn
    opp = not own
    flip = own == chess.BLACK

    for i, pt in enumerate(PIECE_TYPES):
        m_own = board.pieces_mask(pt, own)
        m_opp = board.pieces_mask(pt, opp)
        if flip:
            m_own = chess.flip_vertical(m_own)
            m_opp = chess.flip_vertical(m_opp)
        bb[i] = m_own
        bb[6 + i] = m_opp

    if board.has_kingside_castling_rights(own):
        bb[12] = FULL_BB
    if board.has_queenside_castling_rights(own):
        bb[13] = FULL_BB
    if board.has_kingside_castling_rights(opp):
        bb[14] = FULL_BB
    if board.has_queenside_castling_rights(opp):
        bb[15] = FULL_BB

    if board.ep_square is not None:
        ep_sq = board.ep_square ^ 56 if flip else board.ep_square
        bb[16] = np.uint64(1) << np.uint64(ep_sq)

    own_atk = _attack_mask(board, own)
    opp_atk = _attack_mask(board, opp)
    if flip:
        own_atk = chess.flip_vertical(own_atk)
        opp_atk = chess.flip_vertical(opp_atk)
    bb[17] = own_atk
    bb[18] = opp_atk

    return bb


def encode_move(move: chess.Move, turn: chess.Color) -> int:
    """Encode a chess.Move into canonical from*64 + to index in [0, 4095]."""
    flip = turn == chess.BLACK
    f = move.from_square ^ 56 if flip else move.from_square
    t = move.to_square ^ 56 if flip else move.to_square
    return (f << 6) | t


def unpack_bitboards(bitboards: np.ndarray) -> np.ndarray:
    """SIMD-fast unpack of uint64[..., 19] bitboards into float32[..., 19, 8, 8]."""
    arr = np.ascontiguousarray(bitboards, dtype="<u8")
    prefix_shape = arr.shape
    bits = np.unpackbits(arr.view(np.uint8), bitorder="little")
    return bits.reshape(*prefix_shape, 8, 8).astype(np.float32)


def is_aggressive_move(board: chess.Board, move: chess.Move) -> int:
    """Fast indicator (0/1) for tactical/aggressive moves used as an auxiliary target."""
    if board.gives_check(move):
        return 1
    if board.is_capture(move):
        return 1
    opp_king = board.king(not board.turn)
    if opp_king is not None:
        dist = chess.square_distance(move.to_square, opp_king)
        if dist <= 2:
            return 1
    return 0

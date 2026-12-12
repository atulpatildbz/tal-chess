"""Mikhail Tal-style chess engine package (TalNet + Opening Book + Stockfish MultiPV)."""

from tal.engine import CandidateInfo, MoveDecision, TalEngine

__all__ = ["TalEngine", "MoveDecision", "CandidateInfo"]

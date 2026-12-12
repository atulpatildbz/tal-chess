"""TalEngine: Hybrid Stockfish + TalPolicyNet (pure NumPy) + Mikhail Tal Reranker.

Runs with only `python-chess` and `numpy` at runtime (no PyTorch needed).
"""

from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np

from tal.encoding import encode_board_bitboards, encode_move, unpack_bitboards
from tal.inference_np import NumpyTalPolicyNet
from tal.tactics import (
    FEATURE_NAMES,
    compute_opponent_difficulty,
    extract_candidate_features,
    features_to_vector,
    king_zone_attackers,
    score_to_cp,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"
STOCKFISH_BIN = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"

DEFAULT_WEIGHTS = {
    "eval_loss_pawns": -1.40,
    "is_sf_best": 0.35,
    "sf_rank_inv": 0.45,
    "wdl_win": 0.40,
    "wdl_sharpness": 0.35,
    "tal_log_prob": 0.70,
    "tal_prob": 0.80,
    "is_check": 0.25,
    "is_capture": 0.10,
    "material_sac": 0.55,
    "king_attack_delta": 0.45,
    "piece_forward": 0.15,
    "is_queen_trade": -0.40,
    "creates_threat": 0.25,
    "opp_difficulty": 0.45,
}

AGGRESSION_BOOST = {
    "eval_loss_pawns": 0.35,
    "is_sf_best": -0.25,
    "sf_rank_inv": -0.15,
    "wdl_win": 0.20,
    "wdl_sharpness": 0.55,
    "tal_log_prob": 0.35,
    "tal_prob": 0.50,
    "is_check": 0.30,
    "is_capture": 0.08,
    "material_sac": 0.95,
    "king_attack_delta": 0.65,
    "piece_forward": 0.22,
    "is_queen_trade": -0.65,
    "creates_threat": 0.30,
    "opp_difficulty": 0.70,
}


@dataclass
class CandidateInfo:
    uci: str
    san: str
    rank: int
    cp: int
    tal_prob: float
    tal_score: float
    material_sac: float
    king_attack_delta: float
    opp_difficulty: float
    is_check: bool
    is_queen_trade: bool
    pv_san: list[str]
    allowed: bool = True
    tags: list[str] = field(default_factory=list)

    def describe(self) -> str:
        t = " ".join(self.tags)
        flag = "" if self.allowed else "[out of window] "
        return (
            f"{self.san:<8} sf={self.cp:+5d} tal={self.tal_prob*100:4.1f}% "
            f"score={self.tal_score:+6.2f} {flag}{t}"
        )


@dataclass
class MoveDecision:
    move: chess.Move
    san: str
    source: str
    eval_cp: int
    best_cp: int
    tags: list[str]
    candidates: list[CandidateInfo] = field(default_factory=list)
    book_hits: int = 0

    def to_server_info(self) -> dict[str, Any]:
        """Format compatible with chess-aggressive's server.py / board.html UI."""
        bonus: dict[str, int] = {}
        if self.source == "tal_book":
            bonus["tal_book"] = self.book_hits or 1
        else:
            chosen = next((c for c in self.candidates if c.uci == self.move.uci()), None)
            if chosen is not None:
                if chosen.material_sac >= 0.3:
                    bonus["sac"] = int(round(chosen.material_sac * 100))
                if chosen.king_attack_delta >= 0.45:
                    bonus["kzone"] = int(round(chosen.king_attack_delta * 100))
                if chosen.opp_difficulty >= 0.65:
                    bonus["sharp"] = int(round(chosen.opp_difficulty * 100))
                if chosen.is_check:
                    bonus["check"] = 25
                if chosen.tal_prob >= 0.20:
                    bonus["tal_instinct"] = int(round(chosen.tal_prob * 100))
        return {
            "move": self.move.uci(),
            "san": self.san,
            "source": self.source,
            "eval": self.eval_cp if self.source != "tal_book" else None,
            "best_eval": self.best_cp if self.source != "tal_book" else None,
            "bonus": bonus,
            "tags": self.tags,
            "candidates": [
                {
                    "san": c.san,
                    "eval": c.cp,
                    "score": round(c.tal_score * 100),
                    "tal_pct": round(c.tal_prob * 100),
                    "allowed": c.allowed,
                }
                for c in self.candidates[:6]
            ],
        }


class TalEngine:
    def __init__(
        self,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        stockfish_path: str | None = None,
        *,
        tal_style: int = 85,
        max_eval_loss_cp: int = 90,
        skill_elo: int | None = None,
        use_book: bool = True,
        multipv: int = 8,
        threads: int = 2,
        hash_mb: int = 64,
        use_opp_difficulty: bool = True,
        seed: int | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        sf_path = stockfish_path or shutil.which("stockfish") or STOCKFISH_BIN
        if not sf_path:
            raise RuntimeError("stockfish not found in PATH")
        self.stockfish_path = sf_path
        self.tal_style = int(max(0, min(100, tal_style)))
        self.max_eval_loss_cp = int(max(0, min(300, max_eval_loss_cp)))
        self.skill_elo = skill_elo
        self.use_book = use_book
        self.multipv = max(2, multipv)
        self.use_opp_difficulty = use_opp_difficulty
        self.rng = random.Random(seed)

        book_path = self.models_dir / "tal_opening_book.json"
        self.book: dict[str, list[dict]] = (
            json.loads(book_path.read_text()) if book_path.exists() else {}
        )

        reranker_path = self.models_dir / "tal_reranker.json"
        if reranker_path.exists():
            raw = json.loads(reranker_path.read_text())
            self.base_weights = {
                k: float(raw["weights"].get(k, DEFAULT_WEIGHTS[k])) for k in FEATURE_NAMES
            }
        else:
            self.base_weights = dict(DEFAULT_WEIGHTS)

        npz_path = self.models_dir / "tal_policy_np.npz"
        self.policy_net = NumpyTalPolicyNet(npz_path) if npz_path.exists() else None

        self.sf = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
        self._configure_stockfish(threads=threads, hash_mb=hash_mb)

    def _configure_stockfish(self, threads: int = 2, hash_mb: int = 64) -> None:
        cfg: dict[str, Any] = {
            "Threads": threads,
            "Hash": hash_mb,
            "UCI_ShowWDL": True,
        }
        if self.skill_elo is not None:
            clamped = max(1320, min(3190, int(self.skill_elo)))
            cfg["UCI_LimitStrength"] = True
            cfg["UCI_Elo"] = clamped
        else:
            cfg["UCI_LimitStrength"] = False
        self.sf.configure(cfg)

    def configure(
        self,
        *,
        tal_style: int | None = None,
        max_eval_loss_cp: int | None = None,
        skill_elo: int | None | str = "UNCHANGED",
        use_book: bool | None = None,
        use_opp_difficulty: bool | None = None,
    ) -> None:
        if tal_style is not None:
            self.tal_style = int(max(0, min(100, tal_style)))
        if max_eval_loss_cp is not None:
            self.max_eval_loss_cp = int(max(0, min(300, max_eval_loss_cp)))
        if use_book is not None:
            self.use_book = bool(use_book)
        if use_opp_difficulty is not None:
            self.use_opp_difficulty = bool(use_opp_difficulty)
        if skill_elo != "UNCHANGED":
            self.skill_elo = None if skill_elo is None else int(skill_elo)
            if self.skill_elo is not None:
                clamped = max(1320, min(3190, self.skill_elo))
                self.sf.configure({"UCI_LimitStrength": True, "UCI_Elo": clamped})
            else:
                self.sf.configure({"UCI_LimitStrength": False})

    def close(self) -> None:
        try:
            self.sf.quit()
        except Exception:
            pass

    def __enter__(self) -> "TalEngine":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _lookup_book(self, board: chess.Board) -> tuple[chess.Move, int] | None:
        if not self.use_book or not self.book or self.tal_style < 10:
            return None
        fen_key = " ".join(board.fen().split(" ")[:4])
        entries = self.book.get(fen_key)
        if not entries:
            return None

        valid: list[tuple[chess.Move, float, int]] = []
        total_hits = 0
        for e in entries:
            mv = chess.Move.from_uci(e["uci"])
            if not board.is_legal(mv):
                continue
            cnt = int(e["count"])
            score = float(e["score"])
            total_hits += cnt
            w = (cnt ** 0.85) * (0.5 + score)
            valid.append((mv, w, cnt))

        if not valid:
            return None

        weights = [v[1] for v in valid]
        chosen_idx = self.rng.choices(range(len(valid)), weights=weights, k=1)[0]
        return valid[chosen_idx][0], total_hits

    def _policy_probs(self, board: chess.Board) -> dict[str, float]:
        legal_moves = list(board.legal_moves)
        if self.policy_net is None or not legal_moves:
            u = 1.0 / max(1, len(legal_moves))
            return {m.uci(): u for m in legal_moves}

        bb = encode_board_bitboards(board)
        planes = unpack_bitboards(bb)
        row = self.policy_net.predict_logits(planes)

        turn = board.turn
        ids = [encode_move(m, turn) for m in legal_moves]
        legal_logits = row[ids]
        max_l = float(np.max(legal_logits))
        exps = np.exp(legal_logits - max_l)
        probs = exps / float(np.sum(exps))
        return {m.uci(): float(p) for m, p in zip(legal_moves, probs)}

    def _active_weights(self) -> np.ndarray:
        s = self.tal_style / 100.0
        w = []
        for name in FEATURE_NAMES:
            base = self.base_weights[name]
            if s >= 0.5:
                extra_alpha = (s - 0.5) * 2.0
                val = base + extra_alpha * AGGRESSION_BOOST[name]
            else:
                blend = s * 2.0
                sf_only = -5.0 if name == "eval_loss_pawns" else (3.0 if name == "is_sf_best" else 0.0)
                val = sf_only * (1.0 - blend) + base * blend
            w.append(val)
        return np.array(w, dtype=np.float64)

    def _format_pv_san(self, board: chess.Board, pv: list[chess.Move], max_len: int = 5) -> list[str]:
        b = board.copy(stack=False)
        out = []
        for mv in pv[:max_len]:
            if not b.is_legal(mv):
                break
            out.append(b.san(mv))
            b.push(mv)
        return out

    def choose_move(
        self,
        board: chess.Board,
        *,
        depth: int | None = None,
        movetime_ms: int | None = 350,
        deterministic: bool = False,
    ) -> MoveDecision:
        """Select a Mikhail Tal-style move with Stockfish tactical backing."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available")

        if len(legal_moves) == 1:
            mv = legal_moves[0]
            return MoveDecision(
                move=mv,
                san=board.san(mv),
                source="stockfish_forced",
                eval_cp=0,
                best_cp=0,
                tags=["Only Legal Move"],
            )

        book_hit = self._lookup_book(board)
        if book_hit is not None:
            mv, hits = book_hit
            return MoveDecision(
                move=mv,
                san=board.san(mv),
                source="tal_book",
                eval_cp=0,
                best_cp=0,
                tags=["Tal Opening Book"],
                book_hits=hits,
            )

        if depth is not None:
            limit = chess.engine.Limit(depth=depth)
        else:
            limit = chess.engine.Limit(time=max(0.05, (movetime_ms or 350) / 1000.0))

        mpv = min(self.multipv, len(legal_moves))
        infos = self.sf.analyse(board, limit, multipv=mpv)
        if not isinstance(infos, list):
            infos = [infos]

        turn = board.turn
        best_cp = score_to_cp(infos[0]["score"], turn)

        if self.tal_style == 0:
            mv = infos[0]["pv"][0]
            return MoveDecision(
                move=mv,
                san=board.san(mv),
                source="stockfish_pure",
                eval_cp=best_cp,
                best_cp=best_cp,
                tags=["Stockfish #1"],
            )

        prob_map = self._policy_probs(board)
        weights = self._active_weights()
        k_atk_before = king_zone_attackers(board, turn)

        if best_cp >= 8500:
            allowed_loss = 0
        elif best_cp >= 350:
            allowed_loss = min(self.max_eval_loss_cp, 95)
        elif best_cp <= -350:
            allowed_loss = int(self.max_eval_loss_cp * 1.25)
        else:
            allowed_loss = self.max_eval_loss_cp

        effective_budget = int(allowed_loss * (0.35 + 0.65 * (self.tal_style / 100.0)))

        candidates: list[CandidateInfo] = []
        eligible_indices: list[int] = []

        for rank, info in enumerate(infos):
            pv = info.get("pv") or []
            if not pv:
                continue
            mv = pv[0]
            cp = score_to_cp(info["score"], turn)
            loss_cp = best_cp - cp

            wdl_obj = info.get("wdl")
            if wdl_obj is not None:
                w_pov = wdl_obj.pov(turn)
                tot = max(1, w_pov.wins + w_pov.draws + w_pov.losses)
                wdl_tuple = (w_pov.wins / tot, w_pov.draws / tot, w_pov.losses / tot)
            else:
                wp = 1.0 / (1.0 + math.exp(-max(-1000, min(1000, cp)) / 180.0))
                wdl_tuple = (wp, 0.0, 1.0 - wp)

            opp_diff = 0.0
            if self.use_opp_difficulty and rank < 4 and loss_cp <= max(effective_budget + 30, 100):
                b_after = board.copy(stack=False)
                b_after.push(mv)
                opp_diff = compute_opponent_difficulty(self.sf, b_after, depth=6)

            p_tal = max(prob_map.get(mv.uci(), 1e-6), 1e-6)
            feats = extract_candidate_features(
                board,
                mv,
                rank=rank,
                move_cp=cp,
                best_cp=best_cp,
                wdl_tuple=wdl_tuple,
                pv=pv[:4],
                tal_prob=p_tal,
                tal_log_prob=math.log(p_tal),
                opp_difficulty=opp_diff,
                king_atk_before=k_atk_before,
            )
            vec = np.array(features_to_vector(feats), dtype=np.float64)
            score = float(np.dot(vec, weights))

            tags: list[str] = []
            if feats["material_sac"] >= 0.3:
                tags.append("Sacrifice")
            if feats["king_attack_delta"] >= 0.45:
                tags.append("King Attack")
            if feats["opp_difficulty"] >= 0.65:
                tags.append("Sharp / Tricky")
            if feats["is_check"] > 0.5:
                tags.append("Check")
            if p_tal >= 0.25 and rank > 0:
                tags.append("Tal Instinct")
            if rank == 0:
                tags.append("SF #1")

            safe_from_mate = (cp > -8000) or (best_cp <= -8000)
            sac_bonus_cp = (
                25
                if (
                    self.tal_style >= 75
                    and feats["material_sac"] >= 0.3
                    and (feats["king_attack_delta"] >= 0.4 or feats["opp_difficulty"] >= 0.6)
                )
                else 0
            )
            is_allowed = (rank == 0) or (safe_from_mate and loss_cp <= effective_budget + sac_bonus_cp)

            cand = CandidateInfo(
                uci=mv.uci(),
                san=board.san(mv),
                rank=rank,
                cp=cp,
                tal_prob=p_tal,
                tal_score=score,
                material_sac=feats["material_sac"],
                king_attack_delta=feats["king_attack_delta"],
                opp_difficulty=feats["opp_difficulty"],
                is_check=feats["is_check"] > 0.5,
                is_queen_trade=feats["is_queen_trade"] > 0.5,
                pv_san=self._format_pv_san(board, pv, max_len=5),
                allowed=is_allowed,
                tags=tags,
            )
            idx = len(candidates)
            candidates.append(cand)
            if is_allowed:
                eligible_indices.append(idx)

        eligible_indices.sort(key=lambda i: candidates[i].tal_score, reverse=True)

        if deterministic or len(eligible_indices) == 1 or self.tal_style < 30:
            picked_idx = eligible_indices[0]
        else:
            top_k = eligible_indices[:2]
            top_scores = np.array([candidates[i].tal_score for i in top_k], dtype=np.float64)
            scaled = (top_scores - np.max(top_scores)) / 0.20
            probs = np.exp(scaled)
            probs /= np.sum(probs)
            picked_idx = self.rng.choices(top_k, weights=probs.tolist(), k=1)[0]

        chosen = candidates[picked_idx]
        ranked_display = sorted(candidates, key=lambda c: c.tal_score, reverse=True)[:6]

        return MoveDecision(
            move=chess.Move.from_uci(chosen.uci),
            san=chosen.san,
            source="tal_hybrid",
            eval_cp=chosen.cp,
            best_cp=best_cp,
            tags=chosen.tags or ["Dynamic"],
            candidates=ranked_display,
        )

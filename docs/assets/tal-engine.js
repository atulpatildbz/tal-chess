/**
 * TalEngine Browser Runtime (100% Client-Side WASM)
 *
 * Combines:
 *   1. Mikhail Tal's 1,654-position opening book (tal_opening_book.json)
 *   2. Stockfish 18 NNUE Lite Single-Threaded WASM (Web Worker, no SharedArrayBuffer)
 *   3. TalPolicyNet compiled from Rust to 25 KB WebAssembly (tal_net.wasm + tal_policy.bin)
 *   4. Calibrated 15-feature Tal reranker (tal_reranker.json) with PV sacrifice detection,
 *      king-zone pressure, queen-trade avoidance, and "Deep Dark Forest" opponent sharpness.
 */

import { Chess } from "../vendor/chess.js";

const PIECE_INDEX = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const PIECE_VALUES = { p: 1.0, n: 3.0, b: 3.2, r: 5.0, q: 9.0, k: 0.0 };

export const FEATURE_NAMES = [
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
];

const AGGRESSION_BOOST = {
  eval_loss_pawns: 0.35,
  is_sf_best: -0.25,
  sf_rank_inv: -0.15,
  wdl_win: 0.20,
  wdl_sharpness: 0.55,
  tal_log_prob: 0.35,
  tal_prob: 0.50,
  is_check: 0.30,
  is_capture: 0.08,
  material_sac: 0.95,
  king_attack_delta: 0.65,
  piece_forward: 0.22,
  is_queen_trade: -0.65,
  creates_threat: 0.30,
  opp_difficulty: 0.70,
};

// -------------------- Square & Attack Helpers --------------------

export function sqNameToIndex(sq) {
  const f = sq.charCodeAt(0) - 97; // 'a' = 0
  const r = sq.charCodeAt(1) - 49; // '1' = 0
  return r * 8 + f;
}

export function indexToSqName(idx) {
  return String.fromCharCode(97 + (idx & 7)) + String.fromCharCode(49 + (idx >> 3));
}

/**
 * Compute an 8x8 occupancy array (64 elements: null or {type, color}) indexed by
 * python-chess square index (0=a1 .. 63=h8).
 */
function boardToArray(chess) {
  const grid = new Array(64).fill(null);
  const b = chess.board(); // row 0 = rank 8, row 7 = rank 1
  for (let row = 0; row < 8; row++) {
    const rank = 7 - row;
    for (let file = 0; file < 8; file++) {
      const cell = b[row][file];
      if (cell) grid[rank * 8 + file] = cell;
    }
  }
  return grid;
}

const KNIGHT_DELTAS = [
  [-2, -1], [-2, 1], [-1, -2], [-1, 2],
  [1, -2], [1, 2], [2, -1], [2, 1],
];
const KING_DELTAS = [
  [-1, -1], [-1, 0], [-1, 1],
  [0, -1],           [0, 1],
  [1, -1],  [1, 0],  [1, 1],
];
const BISHOP_DIRS = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
const ROOK_DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
const QUEEN_DIRS = [...BISHOP_DIRS, ...ROOK_DIRS];

function pieceAttacks(grid, sq, piece, outArr) {
  const r0 = sq >> 3;
  const f0 = sq & 7;
  const t = piece.type;

  if (t === "p") {
    const dr = piece.color === "w" ? 1 : -1;
    const r = r0 + dr;
    if (r >= 0 && r < 8) {
      if (f0 > 0) outArr[r * 8 + (f0 - 1)] = 1;
      if (f0 < 7) outArr[r * 8 + (f0 + 1)] = 1;
    }
    return;
  }
  if (t === "n") {
    for (const [dr, df] of KNIGHT_DELTAS) {
      const r = r0 + dr, f = f0 + df;
      if (r >= 0 && r < 8 && f >= 0 && f < 8) outArr[r * 8 + f] = 1;
    }
    return;
  }
  if (t === "k") {
    for (const [dr, df] of KING_DELTAS) {
      const r = r0 + dr, f = f0 + df;
      if (r >= 0 && r < 8 && f >= 0 && f < 8) outArr[r * 8 + f] = 1;
    }
    return;
  }
  const dirs = t === "b" ? BISHOP_DIRS : t === "r" ? ROOK_DIRS : QUEEN_DIRS;
  for (const [dr, df] of dirs) {
    let r = r0 + dr, f = f0 + df;
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
      const s = r * 8 + f;
      outArr[s] = 1;
      if (grid[s]) break;
      r += dr;
      f += df;
    }
  }
}

function computeAttackMap(grid, color) {
  const atk = new Uint8Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const p = grid[sq];
    if (p && p.color === color) pieceAttacks(grid, sq, p, atk);
  }
  return atk;
}

/**
 * Exact canonical (19, 8, 8) float32 board encoder matching Python's `tal/encoding.py`.
 */
export function encodeBoardPlanes(chess) {
  const planes = new Float32Array(19 * 64);
  const grid = boardToArray(chess);
  const own = chess.turn(); // 'w' or 'b'
  const opp = own === "w" ? "b" : "w";
  const flip = own === "b";

  for (let sq = 0; sq < 64; sq++) {
    const p = grid[sq];
    if (!p) continue;
    const cSq = flip ? (sq ^ 56) : sq;
    const plane = (p.color === own ? 0 : 6) + PIECE_INDEX[p.type];
    planes[plane * 64 + cSq] = 1.0;
  }

  // Castling rights from FEN
  const fenParts = chess.fen().split(" ");
  const castling = fenParts[2] || "-";
  const ownK = own === "w" ? castling.includes("K") : castling.includes("k");
  const ownQ = own === "w" ? castling.includes("Q") : castling.includes("q");
  const oppK = opp === "w" ? castling.includes("K") : castling.includes("k");
  const oppQ = opp === "w" ? castling.includes("Q") : castling.includes("q");
  if (ownK) planes.fill(1.0, 12 * 64, 13 * 64);
  if (ownQ) planes.fill(1.0, 13 * 64, 14 * 64);
  if (oppK) planes.fill(1.0, 14 * 64, 15 * 64);
  if (oppQ) planes.fill(1.0, 15 * 64, 16 * 64);

  // En passant square
  const ep = fenParts[3];
  if (ep && ep !== "-") {
    const epSq = sqNameToIndex(ep);
    const cEp = flip ? (epSq ^ 56) : epSq;
    planes[16 * 64 + cEp] = 1.0;
  }

  // Own & Opponent attack maps
  const ownAtk = computeAttackMap(grid, own);
  const oppAtk = computeAttackMap(grid, opp);
  for (let sq = 0; sq < 64; sq++) {
    const cSq = flip ? (sq ^ 56) : sq;
    if (ownAtk[sq]) planes[17 * 64 + cSq] = 1.0;
    if (oppAtk[sq]) planes[18 * 64 + cSq] = 1.0;
  }

  return planes;
}

export function encodeMoveCanonical(fromSqName, toSqName, turn) {
  let f = sqNameToIndex(fromSqName);
  let t = sqNameToIndex(toSqName);
  if (turn === "b") {
    f ^= 56;
    t ^= 56;
  }
  return (f << 6) | t;
}

// -------------------- Tactical Features (Deterministic) --------------------

function materialBalance(chess, color) {
  const grid = boardToArray(chess);
  let total = 0.0;
  for (let sq = 0; sq < 64; sq++) {
    const p = grid[sq];
    if (!p || p.type === "k") continue;
    const v = PIECE_VALUES[p.type];
    total += p.color === color ? v : -v;
  }
  return total;
}

function kingZoneAttackers(chess, attackerColor) {
  const grid = boardToArray(chess);
  const opp = attackerColor === "w" ? "b" : "w";
  let oppKingSq = -1;
  for (let sq = 0; sq < 64; sq++) {
    if (grid[sq] && grid[sq].color === opp && grid[sq].type === "k") {
      oppKingSq = sq;
      break;
    }
  }
  if (oppKingSq < 0) return 0.0;

  const ring = new Uint8Array(64);
  ring[oppKingSq] = 1;
  const kr = oppKingSq >> 3, kf = oppKingSq & 7;
  for (const [dr, df] of KING_DELTAS) {
    const r = kr + dr, f = kf + df;
    if (r >= 0 && r < 8 && f >= 0 && f < 8) ring[r * 8 + f] = 1;
  }

  const weights = { p: 0.5, n: 1.2, b: 1.2, r: 1.5, q: 2.2 };
  let score = 0.0;
  const tmpAtk = new Uint8Array(64);

  for (let sq = 0; sq < 64; sq++) {
    const p = grid[sq];
    if (!p || p.color !== attackerColor || p.type === "k") continue;
    tmpAtk.fill(0);
    pieceAttacks(grid, sq, p, tmpAtk);
    let hits = 0;
    for (let s = 0; s < 64; s++) {
      if (tmpAtk[s] && ring[s]) hits++;
    }
    if (hits > 0) {
      score += weights[p.type] * (1.0 + 0.25 * (hits - 1));
    }
  }
  return score;
}

function parseUci(uci) {
  return {
    from: uci.slice(0, 2),
    to: uci.slice(2, 4),
    promotion: uci.length > 4 ? uci[4] : undefined,
  };
}

function detectPvSacrifice(fen, pvUcis, turn) {
  if (!pvUcis || !pvUcis.length) return 0.0;
  const b = new Chess(fen);
  const mat0 = materialBalance(b, turn);
  let minDelta = 0.0;
  const maxPlies = Math.min(pvUcis.length, 4);

  for (let i = 0; i < maxPlies; i++) {
    const mv = b.move(parseUci(pvUcis[i]));
    if (!mv) break;
    if (i === 1 || i === 3) {
      const delta = materialBalance(b, turn) - mat0;
      if (delta < minDelta) minDelta = delta;
    }
  }

  if (minDelta <= -0.9) return Math.min(-minDelta, 6.0) / 3.0;
  return 0.0;
}

function extractCandidateFeatures(fen, moveObj, opts) {
  const {
    rank, moveCp, bestCp, wdlTuple, pvUcis, talProb, talLogProb,
    oppDifficulty, kingAtkBefore,
  } = opts;

  const b = new Chess(fen);
  const turn = b.turn();
  const opp = turn === "w" ? "b" : "w";

  const evalLossPawns = Math.max(0.0, Math.min(5.0, (bestCp - moveCp) / 100.0));
  const [winP, , lossP] = wdlTuple;
  const wdlSharpness = Math.min(winP, lossP) * 2.0;

  const movedPiece = b.get(moveObj.from);
  const capturedPiece = b.get(moveObj.to);
  const isCapture = (capturedPiece || moveObj.flags?.includes("e")) ? 1.0 : 0.0;
  const isQueenTrade = (capturedPiece?.type === "q" && movedPiece?.type === "q") ? 1.0 : 0.0;

  let fRank = moveObj.from.charCodeAt(1) - 49;
  let tRank = moveObj.to.charCodeAt(1) - 49;
  if (turn === "b") {
    fRank = 7 - fRank;
    tRank = 7 - tRank;
  }
  const pieceForward = (movedPiece && movedPiece.type !== "k" && tRank > fRank && tRank >= 4) ? 1.0 : 0.0;

  b.move({ from: moveObj.from, to: moveObj.to, promotion: moveObj.promotion });
  const isCheck = b.inCheck() ? 1.0 : 0.0;
  const kingAtkAfter = kingZoneAttackers(b, turn);
  const kingAttackDelta = Math.max(-2.0, Math.min(4.0, (kingAtkAfter - kingAtkBefore) / 2.0));

  // Threat detection on destination square
  let createsThreat = 0.0;
  const gridAfter = boardToArray(b);
  const oppAtkAfter = computeAttackMap(gridAfter, opp);
  const toSq = sqNameToIndex(moveObj.to);
  const movedAfter = gridAfter[toSq];
  if (movedAfter) {
    const movedVal = PIECE_VALUES[movedAfter.type];
    const newAtk = new Uint8Array(64);
    pieceAttacks(gridAfter, toSq, movedAfter, newAtk);
    for (let sq = 0; sq < 64; sq++) {
      if (!newAtk[sq]) continue;
      const target = gridAfter[sq];
      if (target && target.color === opp && target.type !== "k") {
        if (PIECE_VALUES[target.type] > movedVal || !oppAtkAfter[sq]) {
          createsThreat = 1.0;
          break;
        }
      }
    }
  }

  const materialSac = detectPvSacrifice(fen, pvUcis, turn);

  return {
    eval_loss_pawns: evalLossPawns,
    is_sf_best: rank === 0 ? 1.0 : 0.0,
    sf_rank_inv: 1.0 / (rank + 1),
    wdl_win: winP,
    wdl_sharpness: wdlSharpness,
    tal_log_prob: talLogProb,
    tal_prob: talProb,
    is_check: isCheck,
    is_capture: isCapture,
    material_sac: materialSac,
    king_attack_delta: kingAttackDelta,
    piece_forward: pieceForward,
    is_queen_trade: isQueenTrade,
    creates_threat: createsThreat,
    opp_difficulty: oppDifficulty,
  };
}

// -------------------- TalPolicyNet WASM Runtime --------------------

export class TalNetWasm {
  constructor() {
    this.exports = null;
    this.ready = false;
  }

  async load(wasmUrl = "./vendor/tal_net.wasm", weightsUrl = "./models/tal_policy.bin") {
    const [wasmResp, weightsResp] = await Promise.all([fetch(wasmUrl), fetch(weightsUrl)]);
    if (!wasmResp.ok) throw new Error(`Failed to fetch ${wasmUrl}: ${wasmResp.status}`);
    if (!weightsResp.ok) throw new Error(`Failed to fetch ${weightsUrl}: ${weightsResp.status}`);

    const [wasmBuf, weightsBuf] = await Promise.all([
      wasmResp.arrayBuffer(),
      weightsResp.arrayBuffer(),
    ]);
    await this.loadFromBuffers(wasmBuf, weightsBuf);
  }

  async loadFromBuffers(wasmBuf, weightsBuf) {
    const { instance } = await WebAssembly.instantiate(wasmBuf, {});
    const ex = instance.exports;
    const wPtr = ex.alloc(weightsBuf.byteLength);
    new Uint8Array(ex.memory.buffer, wPtr, weightsBuf.byteLength).set(new Uint8Array(weightsBuf));
    const rc = ex.init_weights(wPtr, weightsBuf.byteLength / 4);
    if (rc !== 0) throw new Error(`TalPolicyNet WASM init_weights failed (rc=${rc})`);
    this.exports = ex;
    this.ready = true;
  }

  predictLogits(planes) {
    if (!this.ready) throw new Error("TalNetWasm not initialized");
    const ex = this.exports;
    const inPtr = ex.get_input_ptr();
    new Float32Array(ex.memory.buffer, inPtr, 19 * 64).set(planes);
    const t0 = performance.now();
    const rc = ex.infer();
    const inferMs = performance.now() - t0;
    if (rc !== 0) throw new Error(`TalPolicyNet WASM infer failed (rc=${rc})`);
    const outPtr = ex.get_output_ptr();
    const logits = new Float32Array(ex.memory.buffer, outPtr, 4096).slice();
    return { logits, inferMs };
  }

  predictLegalProbs(chess) {
    const legal = chess.moves({ verbose: true });
    if (!legal.length) return { probMap: new Map(), inferMs: 0 };
    const planes = encodeBoardPlanes(chess);
    const { logits, inferMs } = this.predictLogits(planes);
    const turn = chess.turn();

    let maxL = -Infinity;
    const vals = new Float64Array(legal.length);
    for (let i = 0; i < legal.length; i++) {
      const idx = encodeMoveCanonical(legal[i].from, legal[i].to, turn);
      const v = logits[idx];
      vals[i] = v;
      if (v > maxL) maxL = v;
    }
    let sumExp = 0.0;
    for (let i = 0; i < legal.length; i++) {
      vals[i] = Math.exp(vals[i] - maxL);
      sumExp += vals[i];
    }

    const probMap = new Map();
    for (let i = 0; i < legal.length; i++) {
      const uci = legal[i].from + legal[i].to + (legal[i].promotion || "");
      probMap.set(uci, vals[i] / sumExp);
    }
    return { probMap, inferMs };
  }
}

// -------------------- Stockfish 18 WASM Worker Client --------------------

export class StockfishWasm {
  constructor(workerUrl = "./vendor/stockfish-18-lite-single.js") {
    this.workerUrl = workerUrl;
    this.worker = null;
    this.listeners = [];
    this.lastElo = "UNSET";
    this.lastMultiPv = -1;
  }

  async init() {
    this.worker = new Worker(this.workerUrl);
    this.worker.onmessage = (e) => {
      const line = typeof e.data === "string" ? e.data : String(e.data || "");
      for (const fn of [...this.listeners]) fn(line);
    };
    this.worker.onerror = (err) => {
      console.error("Stockfish WASM Worker error:", err);
    };

    await this._sendAndWait("uci", (l) => l.trim() === "uciok");
    this.worker.postMessage("setoption name UCI_ShowWDL value true");
    await this._sendAndWait("isready", (l) => l.trim() === "readyok");
  }

  _sendAndWait(cmd, pred) {
    return new Promise((resolve) => {
      const fn = (line) => {
        if (pred(line)) {
          this.listeners = this.listeners.filter((x) => x !== fn);
          resolve(line);
        }
      };
      this.listeners.push(fn);
      this.worker.postMessage(cmd);
    });
  }

  async _configure(multipv, skillElo) {
    let dirty = false;
    if (multipv !== this.lastMultiPv) {
      this.worker.postMessage(`setoption name MultiPV value ${multipv}`);
      this.lastMultiPv = multipv;
      dirty = true;
    }
    const normElo = skillElo ? Math.max(1320, Math.min(3190, Number(skillElo))) : null;
    if (normElo !== this.lastElo) {
      if (normElo !== null) {
        this.worker.postMessage("setoption name UCI_LimitStrength value true");
        this.worker.postMessage(`setoption name UCI_Elo value ${normElo}`);
      } else {
        this.worker.postMessage("setoption name UCI_LimitStrength value false");
      }
      this.lastElo = normElo;
      dirty = true;
    }
    if (dirty) {
      await this._sendAndWait("isready", (l) => l.trim() === "readyok");
    }
  }

  async analyse(fen, { multipv = 6, movetimeMs = 500, depth = null, skillElo = null } = {}) {
    await this._configure(multipv, skillElo);

    const byRank = new Map();
    const goCmd = depth ? `go depth ${depth}` : `go movetime ${Math.max(50, Math.round(movetimeMs))}`;

    return new Promise((resolve) => {
      const fn = (line) => {
        if (line.startsWith("info ") && line.includes(" pv ")) {
          const parsed = parseUciInfoLine(line);
          if (parsed && parsed.pv.length > 0) {
            const prev = byRank.get(parsed.multipv);
            if (!prev || parsed.depth >= prev.depth) {
              byRank.set(parsed.multipv, parsed);
            }
          }
        } else if (line.startsWith("bestmove ")) {
          this.listeners = this.listeners.filter((x) => x !== fn);
          const bestTok = line.split(/\s+/)[1];
          const entries = [...byRank.values()].sort((a, b) => a.multipv - b.multipv);
          if (!entries.length && bestTok && bestTok !== "(none)") {
            entries.push({ multipv: 1, depth: 1, cp: 0, wdl: null, pv: [bestTok] });
          }
          resolve(entries);
        }
      };
      this.listeners.push(fn);
      this.worker.postMessage(`position fen ${fen}`);
      this.worker.postMessage(goCmd);
    });
  }

  stop() {
    if (this.worker) this.worker.postMessage("stop");
  }

  terminate() {
    if (this.worker) {
      this.worker.postMessage("quit");
      this.worker.terminate();
      this.worker = null;
    }
  }
}

function parseUciInfoLine(line) {
  const toks = line.trim().split(/\s+/);
  let depth = 0;
  let multipv = 1;
  let cp = 0;
  let wdl = null;
  let pv = [];

  for (let i = 1; i < toks.length; i++) {
    const t = toks[i];
    if (t === "depth") depth = parseInt(toks[++i], 10) || 0;
    else if (t === "multipv") multipv = parseInt(toks[++i], 10) || 1;
    else if (t === "score") {
      const kind = toks[++i];
      const val = parseInt(toks[++i], 10) || 0;
      if (kind === "cp") cp = val;
      else if (kind === "mate") {
        cp = (10000 - Math.min(Math.abs(val), 50) * 50) * (val >= 0 ? 1 : -1);
      }
    } else if (t === "wdl") {
      const w = parseInt(toks[++i], 10) || 0;
      const d = parseInt(toks[++i], 10) || 0;
      const l = parseInt(toks[++i], 10) || 0;
      const tot = Math.max(1, w + d + l);
      wdl = [w / tot, d / tot, l / tot];
    } else if (t === "pv") {
      pv = toks.slice(i + 1);
      break;
    }
  }
  return { depth, multipv, cp, wdl, pv };
}

// -------------------- Hybrid Browser TalEngine --------------------

export class BrowserTalEngine {
  constructor() {
    this.talNet = new TalNetWasm();
    this.sf = new StockfishWasm();
    this.book = {};
    this.baseWeights = {};
    this.ready = false;
  }

  async init(onProgress = () => {}) {
    onProgress("Loading TalPolicyNet (WASM) & Tal opening book...");
    const [, bookResp, rerankResp] = await Promise.all([
      this.talNet.load("./vendor/tal_net.wasm", "./models/tal_policy.bin"),
      fetch("./models/tal_opening_book.json"),
      fetch("./models/tal_reranker.json"),
    ]);
    this.book = await bookResp.json();
    const rerankJson = await rerankResp.json();
    this.baseWeights = rerankJson.weights;

    onProgress("Starting Stockfish 18 NNUE (WASM)...");
    await this.sf.init();
    this.ready = true;
    onProgress("Ready — TalPolicyNet WASM + Stockfish 18 WASM loaded");
  }

  _activeWeights(talStyle) {
    const s = Math.max(0, Math.min(100, talStyle)) / 100.0;
    const out = {};
    for (const name of FEATURE_NAMES) {
      const base = this.baseWeights[name] ?? 0.0;
      if (s >= 0.5) {
        const extra = (s - 0.5) * 2.0;
        out[name] = base + extra * AGGRESSION_BOOST[name];
      } else {
        const blend = s * 2.0;
        const sfOnly = name === "eval_loss_pawns" ? -5.0 : name === "is_sf_best" ? 3.0 : 0.0;
        out[name] = sfOnly * (1.0 - blend) + base * blend;
      }
    }
    return out;
  }

  _lookupBook(chess, talStyle, useBook) {
    if (!useBook || talStyle < 10) return null;
    const fenKey = chess.fen().split(" ").slice(0, 4).join(" ");
    const entries = this.book[fenKey];
    if (!entries || !entries.length) return null;

    const legalUcis = new Set(
      chess.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion || ""))
    );
    const valid = [];
    let totalHits = 0;
    for (const e of entries) {
      if (!legalUcis.has(e.uci)) continue;
      totalHits += e.count;
      const w = Math.pow(e.count, 0.85) * (0.5 + e.score);
      valid.push({ uci: e.uci, w, count: e.count });
    }
    if (!valid.length) return null;

    const sumW = valid.reduce((a, x) => a + x.w, 0);
    let r = Math.random() * sumW;
    for (const v of valid) {
      r -= v.w;
      if (r <= 0) return { uci: v.uci, hits: totalHits };
    }
    return { uci: valid[0].uci, hits: totalHits };
  }

  async _opponentDifficulty(fenAfter, skillElo) {
    const b = new Chess(fenAfter);
    if (b.isGameOver()) return 0.0;
    if (b.moves().length <= 2) return 0.0;
    const infos = await this.sf.analyse(fenAfter, { multipv: 2, depth: 6, skillElo: null });
    if (infos.length < 2) return 0.0;
    const gapPawns = Math.max(0.0, (infos[0].cp - infos[1].cp) / 100.0);
    return Math.min(gapPawns, 4.0) / 2.0;
  }

  async chooseMove(fen, opts = {}) {
    const {
      talStyle = 85,
      maxEvalLossCP = 90,
      skillElo = null,
      useBook = true,
      movetimeMs = 550,
      useOppDifficulty = true,
    } = opts;

    const chess = new Chess(fen);
    const legal = chess.moves({ verbose: true });
    if (!legal.length) throw new Error("No legal moves");

    if (legal.length === 1) {
      const m = legal[0];
      return {
        uci: m.from + m.to + (m.promotion || ""),
        san: m.san,
        source: "stockfish_forced",
        evalCp: 0,
        bestCp: 0,
        tags: ["Only Legal Move"],
        inferMs: 0,
        candidates: [],
      };
    }

    // 1. Tal Opening Book
    const bookHit = this._lookupBook(chess, talStyle, useBook);
    if (bookHit) {
      const mObj = chess.move(parseUci(bookHit.uci));
      return {
        uci: bookHit.uci,
        san: mObj.san,
        source: "tal_book",
        evalCp: 0,
        bestCp: 0,
        bookHits: bookHit.hits,
        tags: ["Tal Opening Book"],
        inferMs: 0,
        candidates: [],
      };
    }

    // 2. Stockfish 18 WASM MultiPV search
    const mpv = Math.min(6, legal.length);
    const sfInfos = await this.sf.analyse(fen, { multipv: mpv, movetimeMs, skillElo });
    const bestCp = sfInfos[0].cp;

    // Pure Stockfish shortcut
    if (talStyle <= 0) {
      const uci = sfInfos[0].pv[0];
      const mObj = chess.move(parseUci(uci));
      return {
        uci,
        san: mObj.san,
        source: "stockfish_pure",
        evalCp: bestCp,
        bestCp,
        tags: ["Stockfish #1"],
        inferMs: 0,
        candidates: [],
      };
    }

    // 3. TalPolicyNet WASM neural move probabilities
    const { probMap, inferMs } = this.talNet.predictLegalProbs(chess);
    const weights = this._activeWeights(talStyle);
    const turn = chess.turn();
    const kAtkBefore = kingZoneAttackers(chess, turn);

    let allowedLoss = maxEvalLossCP;
    if (bestCp >= 8500) allowedLoss = 0;
    else if (bestCp >= 350) allowedLoss = Math.min(maxEvalLossCP, 95);
    else if (bestCp <= -350) allowedLoss = Math.round(maxEvalLossCP * 1.25);
    const effectiveBudget = Math.round(allowedLoss * (0.35 + 0.65 * (talStyle / 100.0)));

    const legalByUci = new Map();
    for (const m of legal) legalByUci.set(m.from + m.to + (m.promotion || ""), m);

    const candidates = [];
    const eligible = [];

    for (let rank = 0; rank < sfInfos.length; rank++) {
      const info = sfInfos[rank];
      const uci = info.pv[0];
      const moveObj = legalByUci.get(uci);
      if (!moveObj) continue;

      const cp = info.cp;
      const lossCp = bestCp - cp;
      let wdlTuple = info.wdl;
      if (!wdlTuple) {
        const wp = 1.0 / (1.0 + Math.exp(-Math.max(-1000, Math.min(1000, cp)) / 180.0));
        wdlTuple = [wp, 0.0, 1.0 - wp];
      }

      let oppDiff = 0.0;
      if (useOppDifficulty && rank < 3 && lossCp <= Math.max(effectiveBudget + 30, 100)) {
        const bAfter = new Chess(fen);
        bAfter.move({ from: moveObj.from, to: moveObj.to, promotion: moveObj.promotion });
        oppDiff = await this._opponentDifficulty(bAfter.fen(), skillElo);
      }

      const pTal = Math.max(probMap.get(uci) || 1e-6, 1e-6);
      const feats = extractCandidateFeatures(fen, moveObj, {
        rank,
        moveCp: cp,
        bestCp,
        wdlTuple,
        pvUcis: info.pv.slice(0, 4),
        talProb: pTal,
        talLogProb: Math.log(pTal),
        oppDifficulty: oppDiff,
        kingAtkBefore: kAtkBefore,
      });

      let score = 0.0;
      for (const name of FEATURE_NAMES) score += feats[name] * weights[name];

      const tags = [];
      if (feats.material_sac >= 0.3) tags.push("Sacrifice");
      if (feats.king_attack_delta >= 0.45) tags.push("King Attack");
      if (feats.opp_difficulty >= 0.65) tags.push("Sharp / Tricky");
      if (feats.is_check > 0.5) tags.push("Check");
      if (pTal >= 0.25 && rank > 0) tags.push("Tal Instinct");
      if (rank === 0) tags.push("SF #1");

      const safeFromMate = cp > -8000 || bestCp <= -8000;
      const sacBonus =
        talStyle >= 75 &&
        feats.material_sac >= 0.3 &&
        (feats.king_attack_delta >= 0.4 || feats.opp_difficulty >= 0.6)
          ? 25
          : 0;
      const allowed = rank === 0 || (safeFromMate && lossCp <= effectiveBudget + sacBonus);

      const cand = {
        uci,
        san: moveObj.san,
        rank,
        cp,
        depth: info.depth,
        talProb: pTal,
        talScore: score,
        materialSac: feats.material_sac,
        kingAttackDelta: feats.king_attack_delta,
        oppDifficulty: feats.opp_difficulty,
        allowed,
        tags,
      };
      const idx = candidates.length;
      candidates.push(cand);
      if (allowed) eligible.push(idx);
    }

    eligible.sort((a, b) => candidates[b].talScore - candidates[a].talScore);

    let pickedIdx = eligible[0] ?? 0;
    if (eligible.length >= 2 && talStyle >= 30) {
      const top2 = eligible.slice(0, 2);
      const s0 = candidates[top2[0]].talScore;
      const s1 = candidates[top2[1]].talScore;
      const p0 = 1.0 / (1.0 + Math.exp((s1 - s0) / 0.20));
      pickedIdx = Math.random() < p0 ? top2[0] : top2[1];
    }

    const chosen = candidates[pickedIdx];
    const ranked = [...candidates].sort((a, b) => b.talScore - a.talScore).slice(0, 6);

    return {
      uci: chosen.uci,
      san: chosen.san,
      source: "tal_hybrid",
      evalCp: chosen.cp,
      bestCp,
      depth: chosen.depth,
      tags: chosen.tags.length ? chosen.tags : ["Dynamic"],
      inferMs,
      candidates: ranked,
    };
  }
}

import { Chess } from "../vendor/chess.js";
import { BrowserTalEngine } from "./tal-engine.js";

const $ = (id) => document.getElementById(id);
const FILES = "abcdefgh";
const pieceImg = (p) => `./pieces/${p.color}${p.type.toUpperCase()}.svg`;

const engine = new BrowserTalEngine();
let chess = new Chess();
let userColor = "w";
let flipped = false;
let selectedSq = null;
let lastMove = null;
let busy = false;
let drag = null;
let thinkMs = 600;
let gameGeneration = 0;

// ---------- Subtle synthesized board audio ----------
let audioCtx = null;
function playThock(isCapture) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const t = audioCtx.currentTime;
    const dur = isCapture ? 0.11 : 0.065;
    const buf = audioCtx.createBuffer(1, Math.floor(audioCtx.sampleRate * dur), audioCtx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / data.length, isCapture ? 3 : 6);
    }
    const src = audioCtx.createBufferSource();
    const filter = audioCtx.createBiquadFilter();
    const gain = audioCtx.createGain();
    filter.type = "bandpass";
    filter.frequency.value = isCapture ? 880 : 1480;
    filter.Q.value = 1.2;
    gain.gain.value = isCapture ? 1.2 : 0.85;
    src.buffer = buf;
    src.connect(filter).connect(gain).connect(audioCtx.destination);
    src.start(t);
  } catch {
    // Ignore audio context errors when autoplay restricted
  }
}

// ---------- Board geometry ----------
function sqToXY(sq) {
  const f = FILES.indexOf(sq[0]);
  const r = parseInt(sq[1], 10) - 1;
  return flipped ? [7 - f, r] : [f, 7 - r];
}

function placeEl(el, sq) {
  const [x, y] = sqToXY(sq);
  el.style.left = `${x * 12.5}%`;
  el.style.top = `${y * 12.5}%`;
}

function sqAtPointer(e) {
  const rect = $("board").getBoundingClientRect();
  const x = Math.floor(((e.clientX - rect.left) / rect.width) * 8);
  const y = Math.floor(((e.clientY - rect.top) / rect.height) * 8);
  if (x < 0 || x > 7 || y < 0 || y > 7) return null;
  const f = flipped ? 7 - x : x;
  const r = flipped ? y + 1 : 8 - y;
  return FILES[f] + r;
}

function drawSquares() {
  const boardEl = $("board");
  boardEl.querySelectorAll(".sq").forEach((n) => n.remove());
  for (let x = 0; x < 8; x++) {
    for (let y = 0; y < 8; y++) {
      const f = flipped ? 7 - x : x;
      const r = flipped ? y : 7 - y;
      const div = document.createElement("div");
      div.className = "sq " + ((f + r) % 2 ? "l" : "d");
      div.style.left = `${x * 12.5}%`;
      div.style.top = `${y * 12.5}%`;
      if (x === 0) div.insertAdjacentHTML("beforeend", `<span class="coord r">${r + 1}</span>`);
      if (y === 7) div.insertAdjacentHTML("beforeend", `<span class="coord f">${FILES[f]}</span>`);
      boardEl.prepend(div);
    }
  }
}

function fmtCp(cp) {
  if (cp == null) return "—";
  if (Math.abs(cp) >= 8500) return cp > 0 ? "+M" : "-M";
  return (cp >= 0 ? "+" : "") + (cp / 100).toFixed(2);
}

function renderPlayers() {
  const botTop = !flipped ? userColor === "w" : userColor === "b";
  const styleVal = $("talStyle").value;
  const eloVal = $("skillElo").value;
  const botLabel = `Mikhail Tal (Style ${styleVal}${eloVal ? ` · ~${eloVal}` : ""})`;
  const topHtml = botTop
    ? `<span class="player-name">${botLabel} <span class="thinking-pill ${busy ? "on" : ""}">calculating...</span></span><span>${userColor === "w" ? "Black" : "White"}</span>`
    : `<span class="player-name">You</span><span>${userColor === "w" ? "White" : "Black"}</span>`;
  const botHtml = !botTop
    ? `<span class="player-name">${botLabel} <span class="thinking-pill ${busy ? "on" : ""}">calculating...</span></span><span>${userColor === "w" ? "Black" : "White"}</span>`
    : `<span class="player-name">You</span><span>${userColor === "w" ? "White" : "Black"}</span>`;
  $("topPlayer").innerHTML = topHtml;
  $("bottomPlayer").innerHTML = botHtml;
}

function renderMoves() {
  const hist = chess.history();
  if (!hist.length) {
    $("movesBox").textContent = "—";
    return;
  }
  let out = "";
  for (let i = 0; i < hist.length; i += 2) {
    out += `${Math.floor(i / 2) + 1}. ${hist[i]}${hist[i + 1] ? " " + hist[i + 1] : ""}  `;
  }
  const el = $("movesBox");
  el.textContent = out.trim();
  el.scrollTop = el.scrollHeight;
}

function renderOverlay() {
  const ov = $("overlay");
  if (!chess.isGameOver()) {
    ov.style.display = "none";
    return;
  }
  let title = "Draw";
  let detail = "Draw";
  if (chess.isCheckmate()) {
    const winner = chess.turn() === "w" ? "b" : "w";
    title = winner === userColor ? "You won!" : "Mikhail Tal won!";
    detail = "Checkmate";
  } else if (chess.isStalemate()) {
    detail = "Stalemate";
  } else if (chess.isThreefoldRepetition()) {
    detail = "Threefold repetition";
  } else if (chess.isInsufficientMaterial()) {
    detail = "Insufficient material";
  }
  $("overTitle").textContent = title;
  $("overDetail").textContent = detail;
  ov.style.display = "grid";
}

function renderBoard() {
  const boardEl = $("board");
  boardEl.querySelectorAll(".pc, .hl").forEach((n) => n.remove());

  const addHl = (sq, cls) => {
    const d = document.createElement("div");
    d.className = "hl " + cls;
    placeEl(d, sq);
    boardEl.appendChild(d);
  };

  if (lastMove) {
    addHl(lastMove.from, "last");
    addHl(lastMove.to, "last");
  }

  if (chess.inCheck()) {
    const b = chess.board();
    for (let r = 0; r < 8; r++) {
      for (let f = 0; f < 8; f++) {
        const c = b[r][f];
        if (c && c.type === "k" && c.color === chess.turn()) {
          addHl(FILES[f] + (8 - r), "check");
        }
      }
    }
  }

  if (selectedSq) {
    addHl(selectedSq, "sel");
    const movesFrom = chess.moves({ square: selectedSq, verbose: true });
    const seenTargets = new Set();
    for (const m of movesFrom) {
      if (seenTargets.has(m.to)) continue;
      seenTargets.add(m.to);
      addHl(m.to, chess.get(m.to) ? "ring" : "dot");
    }
  }

  const grid = chess.board();
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = grid[r][f];
      if (!p) continue;
      const sq = FILES[f] + (8 - r);
      const el = document.createElement("div");
      el.className = "pc";
      el.dataset.sq = sq;
      el.style.backgroundImage = `url(${pieceImg(p)})`;
      placeEl(el, sq);
      boardEl.appendChild(el);
    }
  }

  $("fenInput").value = chess.fen();
  renderPlayers();
  renderMoves();
  renderOverlay();
}

function renderTelemetry(dec) {
  if (!dec) {
    $("telemetryMain").textContent = "Make a move to start playing against Mikhail Tal.";
    $("telemetrySub").textContent = "100% local in-browser WebAssembly — zero server round-trips.";
    $("telemetryTags").innerHTML = "";
    $("candTable").style.display = "none";
    return;
  }

  if (dec.source === "tal_book") {
    $("telemetryMain").innerHTML = `Tal played <strong>${dec.san}</strong> from his tournament repertoire`;
    $("telemetrySub").textContent = `${dec.bookHits} Mikhail Tal games reached this position.`;
    $("candTable").style.display = "none";
  } else {
    const diff = dec.bestCp - dec.evalCp;
    $("telemetryMain").innerHTML =
      `Tal played <strong>${dec.san}</strong> &middot; Eval <strong>${fmtCp(dec.evalCp)}</strong>` +
      (diff > 12 ? ` <span style="color:#ff9a7b">(&Delta; -${(diff / 100).toFixed(2)} for attack)</span>` : "");
    $("telemetrySub").textContent =
      `TalPolicyNet WASM: ${dec.inferMs.toFixed(1)} ms` +
      (dec.depth ? ` · Stockfish 18 WASM depth ${dec.depth}` : "");

    if (dec.candidates && dec.candidates.length) {
      $("candTable").style.display = "table";
      $("candBody").innerHTML = dec.candidates
        .map((c) => {
          const note =
            c.materialSac >= 0.3 ? "SAC!" :
            c.kingAttackDelta >= 0.45 ? "King Atk" :
            c.oppDifficulty >= 0.65 ? "Sharp" :
            c.rank === 0 ? "SF#1" : "";
          return `<tr class="${c.uci === dec.uci ? "pick" : ""} ${c.allowed ? "" : "out"}">
            <td>${c.san}</td>
            <td>${fmtCp(c.cp)}</td>
            <td>${Math.round(c.talProb * 100)}%</td>
            <td>${c.talScore.toFixed(2)}</td>
            <td>${note}</td>
          </tr>`;
        })
        .join("");
    } else {
      $("candTable").style.display = "none";
    }
  }

  const hotTags = new Set(["Sacrifice", "King Attack", "Sharp / Tricky", "Tal Instinct", "Tal Opening Book", "Check"]);
  $("telemetryTags").innerHTML = (dec.tags || [])
    .map((t) => `<span class="tag ${hotTags.has(t) ? "hot" : ""}">${t}</span>`)
    .join("");
}

function animateMove(fromSq, toSq) {
  return new Promise((resolve) => {
    const el = $("board").querySelector(`.pc[data-sq="${fromSq}"]`);
    if (!el) return resolve();
    const rect = $("board").getBoundingClientRect();
    const sqPx = rect.width / 8;
    const [x0, y0] = sqToXY(fromSq);
    const [x1, y1] = sqToXY(toSq);
    el.classList.add("anim");
    requestAnimationFrame(() => {
      el.style.transform = `translate(${(x1 - x0) * sqPx}px, ${(y1 - y0) * sqPx}px)`;
    });
    setTimeout(resolve, 165);
  });
}

// ---------- User input (click & drag) ----------
function canUserMove() {
  return engine.ready && !busy && !chess.isGameOver() && chess.turn() === userColor;
}

function openPromotionPicker(toSq, candidates) {
  const box = $("promo");
  box.innerHTML = "";
  for (const p of ["q", "n", "r", "b"]) {
    const btn = document.createElement("button");
    btn.style.backgroundImage = `url(./pieces/${userColor}${p.toUpperCase()}.svg)`;
    btn.onclick = (ev) => {
      ev.stopPropagation();
      box.style.display = "none";
      const match = candidates.find((m) => m.promotion === p);
      if (match) applyUserMove(match);
    };
    box.appendChild(btn);
  }
  const [x, y] = sqToXY(toSq);
  box.style.left = `${x * 12.5}%`;
  box.style.top = `${(y < 4 ? y : y - 3) * 12.5}%`;
  box.style.display = "flex";
}

function tryUserMove(fromSq, toSq) {
  const legal = chess.moves({ square: fromSq, verbose: true }).filter((m) => m.to === toSq);
  if (!legal.length) return false;
  if (legal.length > 1) {
    openPromotionPicker(toSq, legal);
    return true;
  }
  applyUserMove(legal[0]);
  return true;
}

function applyUserMove(moveObj) {
  selectedSq = null;
  const mv = chess.move({ from: moveObj.from, to: moveObj.to, promotion: moveObj.promotion });
  if (!mv) return;
  lastMove = { from: mv.from, to: mv.to };
  playThock(Boolean(mv.captured));
  renderBoard();
  if (!chess.isGameOver()) {
    triggerEngineMove();
  }
}

$("board").addEventListener("pointerdown", (e) => {
  if (!canUserMove() || e.button !== 0 || e.target.closest("#promo, #overlay")) return;
  $("promo").style.display = "none";
  const sq = sqAtPointer(e);
  if (!sq) return;

  if (selectedSq && selectedSq !== sq && tryUserMove(selectedSq, sq)) return;

  const piece = chess.get(sq);
  if (piece && piece.color === userColor) {
    const wasSel = selectedSq === sq;
    selectedSq = sq;
    renderBoard();
    const el = $("board").querySelector(`.pc[data-sq="${sq}"]`);
    if (el) {
      el.classList.add("drag");
      drag = { sq, el, wasSel, moved: false, x0: e.clientX, y0: e.clientY };
      $("board").setPointerCapture(e.pointerId);
      moveDragged(e);
    }
  } else {
    selectedSq = null;
    renderBoard();
  }
});

function moveDragged(e) {
  if (!drag) return;
  const rect = $("board").getBoundingClientRect();
  const sqPx = rect.width / 8;
  const [x, y] = sqToXY(drag.sq);
  const dx = e.clientX - rect.left - sqPx / 2 - x * sqPx;
  const dy = e.clientY - rect.top - sqPx / 2 - y * sqPx;
  drag.el.style.transform = `translate(${dx}px, ${dy}px)`;
}

$("board").addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 4) drag.moved = true;
  moveDragged(e);
});

$("board").addEventListener("pointerup", (e) => {
  if (!drag) return;
  const d = drag;
  drag = null;
  const sq = sqAtPointer(e);
  if (sq && sq !== d.sq && tryUserMove(d.sq, sq)) return;
  if (sq === d.sq && d.wasSel && !d.moved) selectedSq = null;
  renderBoard();
});

// ---------- Engine turn ----------
async function triggerEngineMove() {
  if (!engine.ready || chess.isGameOver()) return;
  const gen = gameGeneration;
  busy = true;
  renderPlayers();

  try {
    const eloVal = $("skillElo").value;
    const dec = await engine.chooseMove(chess.fen(), {
      talStyle: parseInt($("talStyle").value, 10),
      maxEvalLossCP: parseInt($("maxLoss").value, 10),
      skillElo: eloVal ? parseInt(eloVal, 10) : null,
      useBook: $("useBook").checked,
      movetimeMs: thinkMs,
      useOppDifficulty: true,
    });
    if (gen !== gameGeneration) return; // Game was reset while thinking

    const from = dec.uci.slice(0, 2);
    const to = dec.uci.slice(2, 4);
    const promotion = dec.uci.length > 4 ? dec.uci[4] : undefined;
    await animateMove(from, to);
    if (gen !== gameGeneration) return;

    const mv = chess.move({ from, to, promotion });
    if (mv) {
      lastMove = { from: mv.from, to: mv.to };
      playThock(Boolean(mv.captured));
      renderTelemetry(dec);
    }
  } catch (err) {
    console.error("Engine move failed:", err);
    $("telemetryMain").textContent = `Engine error: ${err.message}`;
  } finally {
    if (gen === gameGeneration) {
      busy = false;
      renderBoard();
    }
  }
}

// ---------- Controls ----------
function startNewGame(color = userColor, customFen = null) {
  gameGeneration++;
  engine.sf.stop();
  busy = false;
  userColor = color;
  flipped = color === "b";
  selectedSq = null;
  lastMove = null;
  $("promo").style.display = "none";

  chess = customFen ? new Chess(customFen) : new Chess();
  drawSquares();
  renderTelemetry(null);
  renderBoard();

  if (engine.ready && !chess.isGameOver() && chess.turn() !== userColor) {
    triggerEngineMove();
  }
}

function wireSeg(id, onChange) {
  const el = $(id);
  el.querySelectorAll("button").forEach((btn) => {
    btn.onclick = () => {
      el.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === btn));
      onChange(btn.dataset.v);
    };
  });
}

wireSeg("colorSeg", (v) => startNewGame(v));
wireSeg("thinkSeg", (v) => { thinkMs = parseInt(v, 10); });

$("talStyle").oninput = (e) => {
  $("styleVal").textContent = e.target.value;
  renderPlayers();
};
$("maxLoss").oninput = (e) => {
  $("lossVal").textContent = `${e.target.value} cp`;
};
$("skillElo").onchange = () => renderPlayers();

$("newBtn").onclick = () => startNewGame(userColor);
$("overNewBtn").onclick = () => startNewGame(userColor);
$("flipBtn").onclick = () => {
  flipped = !flipped;
  drawSquares();
  renderBoard();
};
$("undoBtn").onclick = () => {
  if (busy) return;
  chess.undo();
  if (chess.turn() !== userColor) chess.undo();
  const h = chess.history({ verbose: true });
  lastMove = h.length ? { from: h[h.length - 1].from, to: h[h.length - 1].to } : null;
  selectedSq = null;
  renderBoard();
};
$("copyPgnBtn").onclick = async () => {
  try {
    await navigator.clipboard.writeText(chess.pgn() || "*");
    $("copyPgnBtn").textContent = "Copied!";
    setTimeout(() => ($("copyPgnBtn").textContent = "Copy PGN"), 1200);
  } catch {
    // Ignore clipboard error
  }
};
$("loadFenBtn").onclick = () => {
  const fen = $("fenInput").value.trim();
  try {
    new Chess(fen);
    startNewGame(userColor, fen);
  } catch {
    alert("Invalid FEN string");
  }
};

// ---------- Boot WASM models ----------
drawSquares();
renderBoard();
renderTelemetry(null);

(async () => {
  const dot = $("statusDot");
  const txt = $("statusText");
  try {
    await engine.init((msg) => {
      txt.textContent = msg;
    });
    dot.classList.add("ready");
    txt.textContent = "WASM Ready (TalNet 25KB + SF18)";
    if (chess.turn() !== userColor && !chess.isGameOver()) {
      triggerEngineMove();
    }
  } catch (err) {
    console.error(err);
    dot.classList.add("err");
    txt.textContent = `Load error: ${err.message}`;
  }
})();

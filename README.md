# TalChess — Mikhail Tal AI Chess Engine (100% Browser WebAssembly)

Play against a **Mikhail Tal-style chess engine** directly in your browser with **zero backend servers**:

👉 **Live Demo (GitHub Pages):** https://atulpatildbz.github.io/tal-chess/

---

## How It Works (100% Client-Side WASM)

Every move runs locally inside your browser tab:

1. **Mikhail Tal Opening Book** ([tal_opening_book.json](docs/models/tal_opening_book.json)) — 1,654 opening positions extracted from 2,431 Mikhail Tal tournament games, weighted by frequency and win rate.
2. **`TalPolicyNet` in Rust → WebAssembly** ([wasm-talnet/src/lib.rs](wasm-talnet/src/lib.rs) → `25 KB` `tal_net.wasm` + `1.8 MB` `tal_policy.bin`) — a 477K-parameter 6-block 64-channel SE-ResNet with a bilinear square-to-square attention policy head:
   - Pretrained on 320K moves by elite attacking grandmasters (Shirov, Topalov, Morozevich, Kasparov, Bronstein, Alekhine) on Apple M4 GPU (~7,630 pos/s).
   - Fine-tuned on 65,636 Mikhail Tal moves (**40.56% unmasked Top-1 / 76.83% Top-5** on unseen Tal test games).
   - Runs in **~6.6 ms per board** in pure scalar WebAssembly (`< 1e-6` diff vs. PyTorch/NumPy, no `SharedArrayBuffer` required).
3. **Stockfish 18 NNUE Lite Single-Threaded WASM** (`docs/vendor/stockfish-18-lite-single.wasm`) — runs in a standard browser Web Worker at >1M nps with `MultiPV`, `UCI_ShowWDL`, and optional `UCI_Elo` strength calibration.
4. **Calibrated 15-Feature Tal Reranker** ([tal_reranker.json](docs/models/tal_reranker.json)) — combines Stockfish evaluation & WDL, `TalPolicyNet` move probability, PV-verified material sacrifices, king-zone attack deltas, queen-trade avoidance, and "Deep Dark Forest" opponent defensive difficulty.

---

## Measured Benchmarks (Apple M4)

| Benchmark | Result |
|---|---|
| **Unseen Mikhail Tal Test Games** (`n = 477` in SF18 top-8) | Stockfish 18 #1: `57.86%` · `TalPolicyNet`: `44.44%` · **Hybrid `TalEngine`: `60.17%` Top-1 (`+2.31%` over SF18) / `80.92%` Top-2** |
| **vs. 2400-Elo Stockfish 18** (12 games, 6 sharp openings) | **`+12 =0 -0`**, playing `27.4%` sacrificial lines, `20.4%` king-attack moves (2.6× opponent), and `14.1%` checks (4.7× opponent) |
| **vs. Full-Strength Stockfish 18** (12 games, equal depth=9) | `+0 =7 -5`, playing `23.0%` sacrificial moves (vs. SF18's `13.9%`) and `34%` fewer queen trades |

---

## Local Development

### Run the Web App Locally
```bash
python3 -m http.server 8080 --directory docs
# Open http://127.0.0.1:8080
```

### Rebuild the Rust WASM Neural Runtime
```bash
cd wasm-talnet
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/tal_net.wasm ../docs/vendor/tal_net.wasm
```

---

## Credits

- **Stockfish 18 WASM:** [nmrugg/stockfish.js](https://github.com/nmrugg/stockfish.js) (GPLv3)
- **Chess rules:** [chess.js](https://github.com/jhlywa/chess.js) (BSD-2-Clause)
- **Chess pieces:** "cburnett" SVG set by Colin M.L. Burnett from [Lichess](https://github.com/lichess-org/lila) (GPLv2+)

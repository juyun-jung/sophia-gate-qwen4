# sophia-gate-qwen4

A lightweight Rust streaming proxy that detects and breaks **reasoning (`<think>`) loops** in local Qwen4 models (and other OpenAI/Anthropic-compatible reasoning servers) using a 2-stage CPU-only ONNX pipeline:

1. **Stage 1 — Fast semantic revisit check (`all-MiniLM-L6-v2` INT8 via `fastembed`)**
   Splits streamed reasoning into thought blocks and monitors cosine similarity over a sliding window (`w=25`).
2. **Stage 2 — Loop verifier (`DeBERTa-v3-xsmall` INT8 via ONNX Runtime, ~83 MB)**
   Runs on CPU only when Stage 1 flags a revisit (`sim >= 0.82`, `revisit >= 2`), distinguishing genuine iterative checking (`PROGRESS`) from unproductive repetition (`LOOP`).
3. **Escalating intervention**
   - **Soft Pivot**: Injects a short redirection prompt inside `<think>` with a mild `presence_penalty` so the model can finish naturally.
   - **Hard Escape**: Closes `</think>` and continues directly to the final answer or tool call if looping persists or safety-net limits trip.
   - Both interventions strictly respect the caller's original `max_tokens` and `thinking_token_budget`.

---

## At a Glance

- **Token savings**: Minimal intervention on normal requests; on looping requests, median reduction of **~10K tokens (25–70%)** *(live replay `N=79`: budget re-hit rate `56.4% → 27.5%`; extreme-loop simulation `67.8%` saved)*.
- **Loop prevention rate**: Extreme loops **`94.1%`**, severe loops **`85.0%`**, all loops **`69.2%`** *(or **`84.6%`** including Soft Pivot)*.
- **False-positive rate**: **`0%` (`0/20`)** on Hard Escape in the 46-trace streaming test *(intervenes only after repeated confirmation, not on a single spike)*.

*(Indicative estimates from small samples: 46-trace streaming test and `N=79` live replay.)*

---

## Included Model (`v2.6` INT8 ONNX)

Located at [`models/deberta-v3-loop-v25/`](models/deberta-v3-loop-v25/):
- `model.onnx` (~83 MB, dynamic INT8 quantized)
- `tokenizer.json` (~8.3 MB)
- `config.json`, `export_meta.json`

Base model: [`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary) (cleanly re-initialized classification head: `0 = PROGRESS`, `1 = LOOP`), trained on a mix of reasoning-trace loop pairs (`2,015` base rows) and `383` live Qwen4 hard pairs (`370` blind-labeled + `13` high-confidence intervention pairs).

---

## Measured Performance (Honest Summary)

Evaluated on frozen hold-out splits and a 46-trace streaming simulation (thresholds: `hit=0.25`, `soft=0.59`, `safetynet_min_prob=0.15`):

| Metric | Value | Notes |
|---|---:|---|
| Validation AUC (PyTorch FP32) | `0.8124` | `n = 174` frozen val pairs |
| Test AUC (PyTorch FP32) | `0.8510` | `n = 168` frozen test pairs |
| Test AUC (ONNX INT8) | `0.8354` | Slightly below `v2.5` (`0.8395`), passed regression guard |
| Test PR-AUC (ONNX INT8) | `0.7407` | `R@0/2/5% FPR = 0.231 / 0.308 / 0.404` |
| `local_qwen4` Test slice AUC | `0.6444` | Very small slice (`n = 18`, `3` positives) — high variance |
| Ordinary prompt false alarms (`Ord50 > 0.25`) | `11 / 50` | Reduced from `13 / 50` in `v2.5` |
| 46-Trace Streaming — Detection | `Hard 18/26`, `Sev 17/20`, `Ext 16/17` | `ExtMiss = 5.9%` |
| 46-Trace Streaming — False Positives | `NormFP 4`, `TrueFP 0 / 20` | `0.0%` true FP in streaming test (down from `1` in `v2.5`) |
| 46-Trace Streaming — Tokens Saved | `67.8%` | Extreme-loop token reduction |
| CPU Latency (4 threads, Apple Silicon) | `42.8 ms` median | Only runs on Stage-1 candidate blocks |

### Real-World Utility & Honest Limitations
- **What it reliably does**: Cuts wasted tokens and latency on runaway thinking loops. In a partial live Qwen4 budget-hit replay benchmark (`N = 71` items that previously hit the `28,672`-token thinking budget), requests where `sophia-gate` triggered were significantly more likely to finish shorter (`<-1K` tokens: **`72.7%` vs `45.9%`**, Fisher `p = 0.030`) and much less likely to hit the budget ceiling again (**`24.2%` vs `54.1%`**, `p = 0.015`).
- **Known limitations & failure modes**:
  - **Not a magic accuracy booster**: On problems where the model lacks the knowledge to reach the right answer, breaking a loop saves compute and wait time rather than improving correctness.
  - **No large-scale accuracy claim yet**: The live replay above covers `N = 71` budget-hit items, and the frozen `local_qwen4` test slice contains only `n = 18` pairs (`3` positives), so treat single-slice AUC numbers as directional rather than statistically tight.
  - **Borderline classification ambiguity**: Genuine multi-step math/code verification can resemble looping and score around `p ≈ 0.3–0.5`. Multi-hit accumulation (`2` hits for Soft Pivot, `3` hits for Hard Escape) mitigates this, but `Ord50 > 0.25` still flags `11 / 50` ordinary traces at the single-block level.
  - **INT8 quantization drift**: Dynamic INT8 quantization shifts borderline probabilities near `p ≈ 0.5` relative to PyTorch FP32 (and minor rounding differences can appear across ONNX Runtime versions), though extreme scores remain tightly aligned.
  - **Not tested outside reasoning-token streaming**: If an upstream model suppresses or omits raw thinking tokens, or does not support `/v1/completions` continuation, Stage 2 / Soft Pivot / Hard Escape cannot operate.
  - **No training data included**: Only the compiled ONNX verifier weights and code are published.

> **Disclaimer (Coding & Agentic Tasks):** The bundled `v2.6` verifier was primarily trained and evaluated on math, science, and general reasoning traces — **not** specifically on coding or multi-turn agentic workflows. Performance on coding benchmarks (e.g., LiveCodeBench) and real-world coding agents (where legitimate iterative debugging can look like repetition, and where tool-call loops happen across turns rather than inside a single `<think>` block) is currently unvalidated and **may be disappointing**. Use it only as a lightweight helper to curb runaway single-turn thinking loops, not as a general-purpose agent loop guard.

---

## Compatibility

- **APIs supported**:
  - OpenAI Chat Completions (`/v1/chat/completions`, streaming)
  - Anthropic Messages (`/v1/messages`, streaming — automatically rewrites `thinking.display` from `"omitted"` / `"updates"` to `"summarized"` so the upstream emits raw `thinking_delta` text to inspect)
- **Primary tested stack**:
  - Apple Silicon macOS (M-series)
  - Local quantized **Qwen4-35B-A3B** served by Splash (OpenAI/Anthropic-compatible upstream)
  - Clients such as **Claude Code CLI** and benchmark scripts
- **Other platforms & backends**:
  - Works on **macOS / Linux (`arm64` or `x86_64`)** anywhere Rust and `onnxruntime` build.
  - Because the verifier runs purely on CPU, it uses **zero GPU VRAM** and does not compete with the LLM's Metal/CUDA memory.
  - Upstream servers **must** stream raw reasoning text (`reasoning_content`, `<think>...</think>`, or Anthropic `thinking_delta`) and support continuation via `/v1/completions` for Soft Pivot / Hard Escape.
  - `model.onnx` is tuned on Qwen4/QwQ/DeepSeek-R1/s1k-style reasoning traces; other model families may benefit from threshold tuning or incremental retraining (`scripts/retrain_v25.py`).

---

## Build & Run

```bash
cargo build --release
```

Run pointing at your local upstream server (e.g., port `8001`) and using the bundled `v2.6` model:

```bash
./target/release/sophia-gate \
  --listen 127.0.0.1:8000 \
  --upstream http://127.0.0.1:8001 \
  --embedder onnx \
  --verifier true \
  --verifier-model-dir ./models/deberta-v3-loop-v25 \
  --sim-threshold 0.85 \
  --streak-trigger 3 \
  --history-window 25
```

Then point your client to `http://127.0.0.1:8000`.

### Optional Flags / Env Vars
- `SOPHIA_LOG_PATH` (default `~/.cache/sophia-gate/sophia_traces.jsonl`): JSONL trace log of interventions.
- `SOPHIA_LOG_UNCERTAIN=true` + `SOPHIA_HARD_PAIRS_PATH`: Lightweight collector for borderline/high-revisit pairs used by `scripts/retrain_v25.py`.
- `--no-verifier`: Disable Stage-2 DeBERTa verifier and fall back to legacy Stage-1 cosine streak gating.
- `--verifier-hit-threshold`, `--verifier-soft-threshold`, `--verifier-soft-hits`, `--verifier-hard-hits`: Tune sensitivity.

### Viewing Interventions in Claude Code CLI
`sophia-gate` injects notices like `[sophia-gate: soft pivot #1 (...), redirecting]` and `[sophia-gate: hard escape (...), finalizing]` directly into `thinking_delta` (visible with `Ctrl+O`). You can also tail the live log or read `sophia_traces.jsonl` from a `statusLine` script.

---

## Testing

```bash
# Run unit & end-to-end tests
cargo test

# Optionally enable Python-vs-Rust ONNX parity check if you have parity samples
SOPHIA_VERIFIER_MODEL_DIR=./models/deberta-v3-loop-v25 \
SOPHIA_PARITY_SAMPLES=/path/to/parity_samples_v25.json \
cargo test onnx_verifier_matches_python_parity_samples
```

---

## License

MIT — see [`LICENSE`](LICENSE).

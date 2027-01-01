# sophia-gate-qwen4

A lightweight Rust streaming proxy that detects and breaks **reasoning (`<think>`) loops** in local Qwen4 models (and other OpenAI/Anthropic-compatible reasoning servers) using a 2-stage CPU-only ONNX pipeline. Standard usage requires only **Rust + ONNX Runtime** — no Python, no GPU VRAM, and data collection/retraining are **disabled by default**.

### How It Works
1. **Stage 1 — Semantic revisit filter (`all-MiniLM-L6-v2` INT8 via `fastembed`)**
   Splits streamed reasoning into thought blocks and checks cosine similarity over a `100`-block lookback (`--stage1-lookback-window 100`, `sim >= 0.80`, `revisit >= 2`), while keeping the calibrated `rev82` feature over `history_window = 25`.
2. **Stage 2 — Loop verifier (`DeBERTa-v3-xsmall` INT8 ONNX, 50.25 MB total, 32K vocab-pruned)**
   Runs on CPU only for Stage-1 candidates to separate genuine multi-step checking (`PROGRESS`) from unproductive repetition (`LOOP`). Hits are accumulated globally (`bucket_sim = 0.0`, `W = 20`, cooldown `C = 1`, `hit >= 0.60`; SafetyNet and answer convergence OFF by default). A **Novelty Guard** (`--novelty-guard-ntr 0.60`, `--novelty-guard-sim 0.92`) exempts fuzzy matches that introduce substantial new content tokens, while verbatim repeats remain caught.
3. **Macro conditional `zlib` guard *(ON by default)***
   After `20,000` reasoning characters, checks rolling `3,000`-char windows against the preceding `30,000` chars every `2,000` chars using conditional compression novelty (`zn <= 0.46`, `consec = 2`). Normal iterative code drafting (`zn > 0.15`) is exempted while verbatim copy-paste code loops (`zn <= 0.15`) still trigger.
4. **Intervention & Cross-Turn Escalation**
   - **Hard Escape** *(default)*: Rolls back the repeated loop suffix (or keeps full prefix for `macro_zlib_loop`), closes `</think>`, and continues to the final answer or next tool call (`--escape-text-tools` nudges agentic turns to keep acting).
   - **Cross-Turn Cleanup & Escalation** *(default ON, no `presence_penalty`)*: Immediately after any loop-based Hard Escape, replayed poisoned loop tails and `[sophia-gate: ...]` notices are cleaned out of subsequent requests. After **2 consecutive same-context Hard Escapes** (`cos >= 0.45`), Turn 3 appends a short direction-change pivot to the last message; if Turn 3 still escapes, Turn 4+ strips all assistant thinking from the loop-start turn onward (localized KV invalidation) while keeping the pivot; if Turn 4+ still escapes, the entire current `<think>` is cleared with a forced strategy-switch/blocker-report escape.
   - **Soft Pivot** *(optional, OFF by default: `--max-pivots 0`)*: Injects a short redirection prompt inside `<think>` with a mild `presence_penalty` on upstreams that preserve `</think>`.

Both interventions strictly preserve the caller's `max_tokens` and `thinking_token_budget`.

---

## Quick Start

```bash
cargo build --release

./target/release/sophia-gate \
  --listen 127.0.0.1:8000 \
  --upstream http://127.0.0.1:8001 \
  --embedder onnx \
  --verifier true \
  --verifier-model-dir ./models/deberta-v3-loop-v25
```

Point your client to `http://127.0.0.1:8000`. When launched from the repository root, `./models/deberta-v3-loop-v25` is auto-detected (otherwise it falls back to `~/.cache/sophia-gate/models/deberta-v3-loop-v25`).

In **Claude Code CLI**, intervention notices (`[sophia-gate: hard escape (...), finalizing]`) appear inside `thinking_delta` (`Ctrl+O`) and in the live log / `sophia_traces.jsonl`.

---

## Performance & Limitations

### Verifier Hold-Out Metrics (Frozen Splits)

| Metric | Value | Notes |
|---|---:|---|
| Validation AUC (PyTorch FP32) | `0.8117` | `n = 174` frozen val pairs |
| Test AUC (PyTorch FP32) | `0.8775` | `n = 168` frozen test pairs |
| Test AUC (ONNX INT8) | `0.8770` | `n = 168` frozen test pairs |
| Test PR-AUC (ONNX INT8) | `0.7658` | `n = 168` frozen test pairs |
| Ordinary prompt false alarms (`Ord50 > 0.25`) | `10 / 50` | Single-block; multi-hit mitigates |
| CPU Latency (4 threads, Apple Silicon) | `42.61 ms` | Only runs on Stage-1 candidate blocks |
| Package Size (`model.onnx + tokenizer.json`) | `50.25 MB` | Vocab pruned `128,100 → 32,001` |

### Live & Replay Benchmarks

- **Offline coding/agent trace replay**: Catches **`101/101 (100.0%)`** real logged loops, triggers on **`12/249 (4.8%)`** long normal sessions (`0` `macro_zlib` FPs), and preserves `PROG 2/2`.
- **Curated 31-problem hard reasoning benchmark** (`AIME 2025 ≥4K` `n=13`, `GPQA-Diamond 2× Budget-Hit` `n=13`, `LiveCodeBench v6 Long` `n=5`; `Qwen4-35B-A3B IQ3_XXS`, Splash `int8` KV, `temp=0.6`, `thinking_token_budget=28,672`, no `--lora`; blind `Gemini Helium (Medium)` loop audit):

| Config | Acc | Triggered | Mean Tok (Med) | Mean Sec | BudgetHit | `TP/FP/FN/TN` | Prec / Rec / FPR |
|---|---:|---:|---:|---:|---:| :---: | :---: |
| `No-Gate` | `17/31 (54.8%)` | `0/31` | `22,566 (29,103)` | `309.0s` | `19/31` | — | — |
| **`sophia-gate`** | **`20/31 (64.5%)`** | `6/31` | **`16,287 (12,353)`** | **`252.6s`** | **`8/31`** | **`6/0/5/20`** | **`100.0%` / `54.5%` / `0.0%`** |

*(Mean tokens **`-27.8%`**, median **`-57.6%`**, mean latency **`-18.3%`**, **`F1 = 70.6%`**; `TP` breakdown: `5` `verifier_loop`, `1` `macro_zlib_loop`; per-suite accuracy: `AIME 11/13 → 10/13`, `GPQA 6/13 → 6/13`, `LCB 0/5 → 4/5`. The `macro_zlib` code-drafting exemption (`zn > 0.15`) was added after the initial 31-problem run produced 1 code-drafting FP on `livecodebench_v6_18` (`0/25`, `14,158` tok); that single affected item was re-run and re-audited under identical defaults (`25/25`, `9,919` tok, `0` triggers), while the other 30 items never entered the exempted code branch.)*

- **Multi-turn agentic loop stress benchmark** (Anthropic `/v1/messages`, `4` scenarios: real SAT solver loop replay `S1` + 4-turn forced-loop `ST1–ST3` on `aime25_29`, `gpqa_diamond_28`, `gpqa_diamond_135`; Splash `int8` KV, `temp=0.6`, no `--lora`):

| Config | Solved | Total Tok (vs `No-Gate`) | Total Sec (vs `No-Gate`) | Hard Escapes | Notes |
|---|---:|---:|---:|---:|---|
| `No-Gate` | `1/4` | `180,130` | `2,356.2s` | `0` | Repeated 14–17K tok stalls |
| `sophia-gate` *(cross-turn OFF)* | `1/4` | `91,701 (-49.1%)` | `1,793.0s (-23.9%)` | `9` | Replays poisoned `<think>` & notices |
| **`sophia-gate` *(default, ON)*** | **`2/4`** | **`50,352 (-72.0%)`** | **`1,097.8s (-53.4%)`** | `8` | **`-45.1%` tok / `-38.8%` sec vs OFF**; blind A/B `4W-3T-0L` |

*(Across the two suites, Turn 3 pivot, Turn 4 loop-start `thinking` strip, Turn 4 full `<think>` clear, and 1st-escape-onward notice/tail cleanup all fired live with zero protocol errors. On `ST2` (`4/4` full turns in all arms): `62,889 → 14,753 → 13,148` tok with clean `end_turn` loop breakout.)*

### Honest Limitations
- **Structural limit on long-cycle macro loops**: Local block-pair comparison (`MiniLM` + `DeBERTa-v3-xsmall`) handles local repetition and action paralysis well, but is structurally limited on long-cycle conceptual thrashing (e.g., `GPQA-Diamond` derivations cycling across distinct hypotheses every 30–80 blocks). Raising gate aggressiveness further (`SN=on` or `W=100`) pushes `FPR` to `27–30%`, so we recommend handling long-cycle stalls by capping `thinking_token_budget` around **`24K`** (or `16K–20K` for faster coding turns) instead.
- **Not an accuracy booster**: On problems where the model lacks the knowledge to solve the task, breaking a loop saves compute and wait time rather than improving correctness.
- **Requires raw reasoning tokens + `/v1/completions`**: If an upstream hides thinking tokens or lacks `/v1/completions` continuation, loop detection and escape cannot run.
- **INT8 borderline drift**: Dynamic INT8 quantization shifts scores slightly near `p ≈ 0.5` relative to FP32, though extreme scores stay tightly aligned.

---

## Included Model

Located at [`models/deberta-v3-loop-v25/`](models/deberta-v3-loop-v25/):
- `model.onnx` (`47.97 MB`, dynamic INT8 quantized, vocab `32,001`)
- `tokenizer.json` (`2.28 MB`)
- `config.json`, `export_meta.json` (`50.25 MB` total)

Base model: [`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary) (cleanly re-initialized head: `0 = PROGRESS`, `1 = LOOP`), trained on `1,966` base reasoning pairs plus `771` blind-labeled, quality-filtered live Qwen4 hard pairs. **Raw coding, GPQA-Diamond, and HealthBench traces are excluded from the repository.**

---

## Compatibility

> **Verified Stack Only:** Verified live with **Splash + Claude Code CLI** (and OpenAI-compatible benchmark scripts). Other servers (`llama-server`, vLLM, SGLang, LM Studio, Ollama) and agents (OpenCode, Cline, Roo Code, Aider, Codex CLI, etc.) are listed by protocol compatibility only and have not been live-benchmarked here.

- **APIs**:
  - **OpenAI Chat Completions** (`/v1/chat/completions`, streaming)
  - **Anthropic Messages** (`/v1/messages`, streaming) — automatically rewrites `thinking.display` from `"omitted"` / `"updates"` to `"summarized"` so raw `thinking_delta` text can be inspected.
  - **OpenAI Responses API** (`/v1/responses`, streaming) — supports `function_call` / `custom_tool_call` (e.g., `apply_patch`); passes through stateful `previous_response_id` requests unchanged (e2e-tested, not yet live-benchmarked with Codex CLI).
- **Upstreams & fallback**: Splash and `llama.cpp` (`llama-server`) support `/apply-template` + `/v1/completions` natively. If an upstream returns `404`/`405`/`501` for `/apply-template`, `sophia-gate` falls back to a built-in **Qwen ChatML** renderer (still requires raw reasoning streaming and `/v1/completions`).
- **Platforms**: macOS / Linux (`arm64` or `x86_64`) anywhere Rust and `onnxruntime` build.

---

## Configuration & Tuning

All flags accept their matching `SOPHIA_*` environment variable.

### Stage 1 — Candidate Filter & Block Splitting
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--stage1-lookback-window` (`SOPHIA_STAGE1_LOOKBACK_WINDOW`) | `100` | Lookback window for Stage-1 cosine revisit detection. |
| `--stage1-sim-threshold` (`SOPHIA_STAGE1_SIM_THRESHOLD`) | `0.80` | Cosine threshold over the lookback window to invoke Stage 2. |
| `--stage1-revisit-min` (`SOPHIA_STAGE1_REVISIT_MIN`) | `2` | Minimum revisits within the lookback window before calling Stage 2. |
| `--history-window` (`SOPHIA_HISTORY_WINDOW`) | `25` | Sliding window for calibrated `rev82` feature and non-adjacent cycles (`A → B → A → B`). |
| `--min-block-chars` / `--max-block-chars` | `60` / `500` | Min/max thought block length when splitting without discourse markers. |
| `--no-verifier` | `false` | Disable Stage 2 and fall back to legacy Stage-1 cosine streak gating (`--sim-threshold 0.85`, `--streak-trigger 3`). |

### Stage 2 — DeBERTa Loop Verifier
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--verifier-hit-threshold` (`SOPHIA_VERIFIER_HIT_THRESHOLD`) | `0.60` | `P(LOOP)` threshold counted as a cumulative hit. |
| `--verifier-soft-threshold` (`SOPHIA_VERIFIER_SOFT_THRESHOLD`) | `0.59` | Single-block `P(LOOP)` threshold for immediate Soft Pivot. |
| `--verifier-soft-hits` (`SOPHIA_VERIFIER_SOFT_HITS`) | `2` | Cumulative hits needed for Soft Pivot. |
| `--verifier-hard-hits` (`SOPHIA_VERIFIER_HARD_HITS`) | `3` | Cumulative hits needed for Hard Escape (raised to `>= 4` below `--early-hard-hits-blocks` if enabled). |
| `--verifier-hit-cooldown` (`SOPHIA_VERIFIER_HIT_COOLDOWN`) | `1` | Cooldown blocks after a counted hit (`0` disables). |
| `--verifier-hit-bucket-sim` (`SOPHIA_VERIFIER_HIT_BUCKET_SIM`) | `0.0` | Cosine similarity to group hits into per-context buckets (`<= 0.0` = single global bucket, default). |
| `--verifier-hit-window` (`SOPHIA_VERIFIER_HIT_WINDOW`) | `20` | Quiet-window blocks after a bucket's last hit before expiring that bucket (`0` = unbounded). |
| `--early-hard-hits-blocks` / `--min-blocks-before-hard` | `0` / `0` | Optional early-block guards (`0` disables). |
| `--novelty-guard-ntr` (`SOPHIA_NOVELTY_GUARD_NTR`) | `0.60` | Novel content-token ratio threshold exempting fuzzy matches (`<= 0.0` disables). |
| `--novelty-guard-sim` (`SOPHIA_NOVELTY_GUARD_SIM`) | `0.92` | Cosine ceiling below which Novelty Guard applies (verbatim `sim >= 0.94` or `jac >= 0.55` never exempted). |
| `--macro-zlib-threshold` (`SOPHIA_MACRO_ZLIB_THRESHOLD`) | `0.46` | Conditional `zlib` novelty threshold for macro loops (`<= 0.0` disables; code drafting exempted when `zn > 0.15`). |
| `--macro-zlib-consec` (`SOPHIA_MACRO_ZLIB_CONSEC`) | `2` | Consecutive low-novelty macro windows required to trigger Hard Escape. |
| `--macro-zlib-min-chars` / `--macro-zlib-step-chars` | `20000` / `2000` | Start offset and stride (chars) for rolling macro `zlib` checks. |
| `--macro-zlib-hist-chars` / `--macro-zlib-tail-chars` | `30000` / `3000` | Prior history and tail window sizes (chars) for conditional `zlib`. |
| `--verifier-threads` (`SOPHIA_VERIFIER_THREADS`) | `4` | CPU intra-op threads for ONNX Runtime. |

*(Code-drafting blocks with fences or `>= 3` code lines are exempt from Stage-2 hits unless lexical Jaccard similarity is `>= 0.85`.)*

### SafetyNet, Early Exit & Intervention
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--safetynet-revisit` (`SOPHIA_SAFETYNET_REVISIT`) | `0` | Window revisit count forcing Hard Escape (`0` disables; OFF by default to avoid FPs). |
| `--safetynet-streak` (`SOPHIA_SAFETYNET_STREAK`) | `0` | Consecutive blocks `>= --sim-threshold` forcing Hard Escape (`0` disables; OFF by default). |
| `--safetynet-min-prob` (`SOPHIA_SAFETYNET_MIN_PROB`) | `0.45` | Minimum `P(LOOP)` required when SafetyNet flags are enabled. |
| `--answer-convergence-trigger` (`SOPHIA_ANSWER_CONVERGENCE_TRIGGER`) | `0` | Identical consecutive explicit answers (`\boxed{...}`, `final answer is ...`) within 15 blocks for early exit (`0` disables; OFF by default). |
| `--max-pivots` (`SOPHIA_MAX_PIVOTS`) | `0` | Soft Pivots before Hard Escape (`0` recommended on Splash). |
| `--pivot-presence-penalty` (`SOPHIA_PIVOT_PRESENCE_PENALTY`) | `0.25` | `presence_penalty` floor during Soft Pivot continuation. |
| `--pivot-text` / `--escape-text` / `--escape-text-tools` | English default | Custom Soft Pivot, plain Hard Escape, and tool-turn Hard Escape continuation prompts. |
| `--cross-turn-cleanup` (`SOPHIA_CROSS_TURN_CLEANUP`) | `true` | Replace replayed loop-tail thinking and strip `[sophia-gate: ...]` notices on subsequent turns. |
| `--cross-turn-escalation` (`SOPHIA_CROSS_TURN_ESCALATION`) | `true` | Enable Turn-3 pivot and Turn-4+ history thinking strip + full current `<think>` clear (no `presence_penalty`). |
| `--cross-turn-topic-sim` (`SOPHIA_CROSS_TURN_TOPIC_SIM`) | `0.45` | Cosine similarity threshold (max vs active escape chain) to treat consecutive Hard Escapes as the same context. |
| `--cross-turn-pivot-text` | English default | Short direction-change instruction appended on Turn 3+ after 2 consecutive same-context Hard Escapes. |
| `--escalated-escape-text` / `--escalated-escape-text-tools` | English default | Forced strategy-switch / blocker-report escape text used on 4th+ consecutive same-context Hard Escape. |
| `--no-dynamic-budget` (`SOPHIA_DYNAMIC_BUDGET=false`) | auto-inject `true` | Disable automatic `thinking_token_budget` injection when omitted. |

> **Why Soft Pivot is OFF by default on Splash:** Splash's `/v1/chat/completions` rejects assistant prefill, and `/v1/completions` strips special tokens (`</think>`, `<tool_call>`). Without `</think>` in the continuation stream, answers/tools stay trapped inside thinking. Hard Escape avoids this by appending `</think>\n` itself (and `src/tool_parser.rs` recovers stripped bare `<function=NAME>...</function>` calls using the declared tool whitelist).

### Quick Presets
```bash
# Conservative (enable per-context buckets, lower FPR ~5%)
--verifier-hit-bucket-sim 0.55 --verifier-hit-cooldown 2 --verifier-hit-threshold 0.45

# Aggressive (enable SafetyNet for maximum token/latency savings)
--safetynet-revisit 10 --safetynet-streak 4 --safetynet-min-prob 0.45
```

---

## Optional: Data Collection & Custom Retraining

**Both data collection and retraining are OFF by default.** If you want to fine-tune the verifier on your own workload:

### 1. Collect Local Hard Pairs
```bash
./target/release/sophia-gate \
  --listen 127.0.0.1:8000 \
  --upstream http://127.0.0.1:8001 \
  --verifier true \
  --verifier-model-dir ./models/deberta-v3-loop-v25 \
  --log-uncertain true \
  --hard-pairs-path ~/.cache/sophia-gate/sophia_hard_pairs.jsonl
```

Records `uncertain_band`, `intervention`, `high_rev_low_p`, and a 5% background sample with implicit feedback (`ok`, `client_aborted`, `rapid_retry_after_intervention`, `completed_after_intervention`). Logs contain `<think>` snippets — keep them private and do not commit them.

### 2. Retrain INT8 ONNX Verifier
```bash
pip install -r scripts/requirements-retrain.txt

# Check collected pair count (default threshold: 200)
python3 scripts/retrain_v25.py --status

# Recommended: fine-tune on bundled data/splits_v25_public.json + your 200 pairs
python3 scripts/retrain_v25.py --deploy-dir ./models/deberta-v3-loop-v25

# Optional: train standalone on your own pairs only (>=300 pairs, >=60 per class)
python3 scripts/retrain_v25.py --standalone --deploy-dir ./models/deberta-v3-loop-v25
```

The sanitized public base dataset [`data/splits_v25_public.json`](data/splits_v25_public.json) (~4.2 MB) contains `2,063` training pairs (`1,319` `PROGRESS`, `744` `LOOP`) plus frozen `val=174`, `test=168`, and `ord50=50` splits (no GPQA-Diamond or HealthBench data). Supported `--label-mode` options: `interactive`, `auto`, and `import`.

### 3. Delegating Labeling & Retraining to an AI Agent
Once pairs accumulate in `~/.cache/sophia-gate/sophia_hard_pairs.jsonl`, you can hand this prompt to an AI coding agent:

```text
Please blind-label the untrained pairs in ~/.cache/sophia-gate/sophia_hard_pairs.jsonl,
separate and exclude low-quality data, and retrain sophia-gate-qwen4's loop verifier:

1. Pre-filter structurally low-quality records before labeling:
   - Keep only records with len(current_text.strip()) >= 60 and len(matched_text.strip()) >= 60.
   - Collapse near-duplicates within the batch (and vs existing labeled pairs) where
     token_jaccard >= 0.80 on normalized (matched_text + current_text) or normalized
     current_text[:160] matches; keep at most 1 representative per cluster so repeated
     loops from one task do not flood training (live pairs are 2x upsampled).
   - Ignore p_loop, action_taken, collect_reason, and implicit_feedback so labeling stays blind.
2. For each remaining pair, assign:
   - "label": 0 (PROGRESS: genuine new step, self-correction, or distinct case) or
              1 (LOOP: unproductive repetition, paraphrase/indecision loop, or action paralysis).
   - "label_quality": "high" | "medium" | "low", and "label_confidence": 1..5.
   - Mark as "low" (with a brief "drop_reason") if the pair is:
     (a) a raw non-reasoning dump (e.g., DNA/codon/hex/numeric tables or copy-pasted prompts),
     (b) severely truncated mid-sentence/mid-code so LOOP vs PROGRESS cannot be judged reliably,
     (c) genuinely 50/50 borderline/ambiguous (would inject label noise), or
     (d) a contextless boilerplate stub (note: repeated action paralysis confirmed by
         prev1/prev2/matched is valid label=1, not low quality).
3. Separate accepted vs rejected records:
   - Append ONLY accepted records (label_quality in {"high", "medium"} and label_confidence >= 3)
     to ~/.cache/sophia-gate/sophia_hard_pairs_labeled.jsonl, preserving all original fields plus
     "label", "label_quality", and "label_confidence".
   - Save dropped duplicates and low-quality records (with reasons) separately to
     ~/.cache/sophia-gate/sophia_hard_pairs_rejected.jsonl so they are excluded from training.
4. Check accepted sample count before training:
   - Default (uses bundled data/splits_v25_public.json): run once ~200 new pairs are collected.
   - Only if using --standalone without bundled data: require >= 300 pairs (>= 60 per class; 500-1,000 recommended).
5. Install scripts/requirements-retrain.txt if missing, then run:
   python3 scripts/retrain_v25.py --label-mode import --deploy-dir ./models/deberta-v3-loop-v25
6. Report the quality-filter funnel (raw -> deduped -> low-quality dropped -> accepted),
   label distribution, validation/test AUC, CPU latency, and whether the new model passed
   the deployment check.
```

---

## Testing

```bash
cargo test

# Optional Python-vs-Rust ONNX parity test
SOPHIA_VERIFIER_MODEL_DIR=./models/deberta-v3-loop-v25 \
SOPHIA_PARITY_SAMPLES=/path/to/parity_samples_v25.json \
cargo test onnx_verifier_matches_python_parity_samples
```

---

## License

MIT — see [`LICENSE`](LICENSE).

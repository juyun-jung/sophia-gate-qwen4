# sophia-gate-qwen4

A lightweight Rust streaming proxy that detects and breaks **reasoning (`<think>`) loops** in local Qwen4 models (and other OpenAI/Anthropic-compatible reasoning servers) using a 2-stage CPU-only ONNX pipeline. **Data collection and retraining are disabled by default** — standard usage runs purely with Rust + ONNX Runtime (no Python required).

1. **Stage 1 — Fast semantic revisit check (`all-MiniLM-L6-v2` INT8 via `fastembed`)**
   Splits streamed reasoning into thought blocks and monitors cosine similarity over a sliding window (`w=25`).
2. **Stage 2 — Loop verifier (`DeBERTa-v3-xsmall` INT8 via ONNX Runtime, ~83 MB)**
   Runs on CPU only when Stage 1 flags a revisit (`sim >= 0.82`, `revisit >= 2`), distinguishing genuine iterative checking (`PROGRESS`) from unproductive repetition (`LOOP`).
3. **Escalating intervention**
   - **Soft Pivot** *(optional, **OFF by default**: `--max-pivots 0`)*: On upstreams that preserve `</think>`, injects a short redirection prompt inside `<think>` with a mild `presence_penalty` so the model can finish naturally. Disabled by default because Splash's `/v1/completions` strips `</think>` (see [Why Soft Pivot Is Disabled by Default on Splash](#why-soft-pivot-is-disabled-by-default-on-splash)).
   - **Hard Escape**: Closes `</think>` and continues directly to the final answer or tool call if looping persists or safety-net limits trip. On tool-calling agent turns, `--escape-text-tools` nudges the model to invoke the next tool/action instead of concluding early.
   - Both interventions strictly respect the caller's original `max_tokens` and `thinking_token_budget`.
4. **Optional local data collection & custom retraining (OFF by default)**
   If you want to adapt the verifier to your own workloads, you can opt in to local hard-pair logging (`--log-uncertain true`) and retrain a custom INT8 ONNX model with `scripts/retrain_v25.py` (see [Optional: Data Collection & Custom Retraining](#optional-data-collection--custom-retraining)).

---

## At a Glance

- **Token savings**: Minimal intervention on normal requests; on looping requests, median reduction of **~10K tokens (25–70%)** *(live replay `N=79`: budget re-hit rate `56.4% → 27.5%`; extreme-loop simulation `67.8%` saved)*.
- **Loop prevention rate**: Extreme loops **`94.1%`**, severe loops **`85.0%`**, all loops **`69.2%`** *(or **`84.6%`** including Soft Pivot)*.
- **False-positive rate**: **`0%` (`0/20`)** on Hard Escape in the 46-trace streaming test *(intervenes only after repeated confirmation, not on a single spike)*.

*(Indicative estimates from small samples: 46-trace streaming test and `N=79` live replay — both measured on `v2.6`, not yet re-run on `v2.7`.)*

---

## Included Model (`v2.7` INT8 ONNX)

Located at [`models/deberta-v3-loop-v25/`](models/deberta-v3-loop-v25/) *(the `v25` directory and `retrain_v25.py` script names are retained for backwards compatibility)*:
- `model.onnx` (~83 MB, dynamic INT8 quantized)
- `tokenizer.json` (~8.3 MB)
- `config.json`, `export_meta.json`

Base model: [`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary) (cleanly re-initialized classification head: `0 = PROGRESS`, `1 = LOOP`), trained on `2,015` base reasoning pairs plus `663` live Qwen4 hard pairs (including `293` newly blind-labeled coding hard pairs). **Raw coding, GPQA-Diamond, and HealthBench training traces are excluded from the repository** (`data/splits_v25_public.json` remains unchanged).

---

## Measured Performance (Honest Summary)

Evaluated on frozen hold-out splits (`v2.7`, `n = 174` val / `n = 168` test):

| Metric | Value (`v2.7`) | Previous (`v2.6`) | Notes |
|---|---:|---:|---|
| Validation AUC (PyTorch FP32) | `0.7997` | `0.8124` | `n = 174` frozen val pairs |
| Test AUC (PyTorch FP32) | `0.8868` | `0.8510` | `n = 168` frozen test pairs (`+0.0358`) |
| Test AUC (ONNX INT8) | `0.8740` | `0.8354` | `n = 168` frozen test pairs (`+0.0386`) |
| Test PR-AUC (ONNX INT8) | `0.7880` | `0.7407` | `+0.0473` |
| Ordinary prompt false alarms (`Ord50 > 0.25`) | `12 / 50` | `11 / 50` | Single-block threshold; multi-hit mitigates |
| CPU Latency (4 threads, Apple Silicon) | `42.64 ms` | `42.80 ms` | Only runs on Stage-1 candidate blocks |

*(Historical `v2.6` streaming/replay benchmarks — **not yet re-run on `v2.7`**: 46-trace streaming at `0.25/0.59/0.15` gave `Hard 18/26`, `Sev 17/20`, `Ext 16/17`, `ExtMiss = 5.9%`, `NormFP 4`, `TrueFP 0/20 (0.0%)`, `Saved 67.8%`; `N=79` live budget-hit replay below was also measured on `v2.6`.)*

### Real-World Utility & Honest Limitations
- **What it reliably does**: Cuts wasted tokens and latency on runaway thinking loops. In a partial live Qwen4 budget-hit replay benchmark on **`v2.6`** (`N = 79` items that previously hit the `28,672`-token thinking budget), requests where `sophia-gate` triggered (`n = 40`) had a median token change of **`-10,141`** (vs **`-152`** for non-triggered, `n = 39`), were significantly more likely to finish shorter (`<-1K` tokens: **`70.0%` vs `43.6%`**, Fisher `p = 0.024`), and were much less likely to hit the budget ceiling again (**`27.5%` vs `56.4%`**, `p = 0.012`).
- **Known limitations & failure modes**:
  - **Not a magic accuracy booster**: On problems where the model lacks the knowledge to reach the right answer, breaking a loop saves compute and wait time rather than improving correctness.
  - **No large-scale `v2.7` live benchmark yet**: The live replay above covers `N = 79` budget-hit items on `v2.6`, and `v2.7`'s real-world coding/agent gains still need to be confirmed by a fresh live benchmark.
  - **Borderline classification ambiguity**: Genuine multi-step math/code verification can resemble looping and score around `p ≈ 0.3–0.5`. Multi-hit accumulation (`3` hits within `10` blocks for Hard Escape) mitigates this, but `Ord50 > 0.25` still flags `12 / 50` ordinary traces at the single-block level.
  - **INT8 quantization drift**: Dynamic INT8 quantization shifts borderline probabilities near `p ≈ 0.5` relative to PyTorch FP32 (and minor rounding differences can appear across ONNX Runtime versions), though extreme scores remain tightly aligned.
  - **Not tested outside reasoning-token streaming**: If an upstream model suppresses or omits raw thinking tokens, or does not support `/v1/completions` continuation, Stage 2 / Soft Pivot / Hard Escape cannot operate.
  - **No GPQA/HealthBench/LCB raw data included**: All GPQA-Diamond, HealthBench, and newly collected coding benchmark traces are excluded from the repository to prevent benchmark contamination. The sanitized base training splits (`data/splits_v25_public.json`, ~4.2 MB) are included so external users can fine-tune stably with `200` of their own pairs.

> **Disclaimer (Coding & Agentic Tasks):** Although `v2.7` adds `293` blind-labeled coding hard pairs (on top of `342` `Bespoke-Stratos` pairs and `159` sanitized local Qwen4 dev/tool pairs), real-world performance on general coding benchmarks and multi-turn coding agents (where legitimate iterative debugging can look like repetition, and where tool-call loops happen across turns rather than inside a single `<think>` block) has **not yet been validated in a fresh live benchmark** and **may still be disappointing**. Use it only as a lightweight helper to curb runaway single-turn thinking loops, not as a general-purpose agent loop guard.

---

## Compatibility

> **Verified Stack Only:** In practice, this project has **only been verified with Splash + Claude Code CLI** (and our OpenAI-compatible benchmark scripts). All other upstream servers (`llama-server`, vLLM, SGLang, LM Studio, Ollama) and agents (OpenCode, Cline, Roo Code, Aider, Codex CLI, etc.) are **untested in live environments** and listed based on protocol compatibility only.

- **APIs & agents supported**:
  - **OpenAI Chat Completions (`/v1/chat/completions`, streaming)** — protocol-compatible with OpenAI-style agents (e.g., OpenCode, Cline, Roo Code, Aider, Continue, Goose, OpenHands, Hermes; untested live).
  - **Anthropic Messages (`/v1/messages`, streaming)** — verified with **Claude Code CLI** (automatically rewrites `thinking.display` from `"omitted"` / `"updates"` to `"summarized"` so raw `thinking_delta` text is streamed to inspect).
  - **OpenAI Responses API (`/v1/responses`, streaming)** — implemented for **Codex CLI** (matches Splash's `/v1/responses` dialect: monitors `response.reasoning_summary_text.delta` / `response.reasoning_text.delta`, supports `function_call` and `custom_tool_call` such as `apply_patch`, and passes through stateful `previous_response_id` requests unchanged; verified via automated e2e tests, not yet live-benchmarked with Codex CLI).
- **Upstream server binaries**:
  - **Splash**: primary tested and fully supported.
  - **`llama.cpp` (`llama-server`)**: supports `/apply-template`, `/v1/completions`, and reasoning streaming (expected compatible; not directly benchmarked here).
  - **vLLM / SGLang / LM Studio / Ollama**: if the upstream returns `404`/`405`/`501` for `/apply-template`, `sophia-gate` automatically falls back to a built-in **Qwen ChatML** prompt renderer (zero impact on Splash / `llama-server`). Still requires streamed raw reasoning (`reasoning_content`, `<think>...</think>`, or `thinking_delta`) and `/v1/completions` continuation; KV-cache prefix reuse may be lower on non-Qwen chat templates.
- **Platforms & hardware**:
  - Tested on Apple Silicon macOS (M-series) with quantized **Qwen4-35B-A3B**; works on **macOS / Linux (`arm64` or `x86_64`)** wherever Rust and `onnxruntime` build.
  - Because the verifier runs purely on CPU, it uses **zero GPU VRAM** and does not compete with the LLM's Metal/CUDA memory.
  - `model.onnx` is tuned on Qwen4/QwQ/DeepSeek-R1/s1k-style reasoning traces; other model families may benefit from threshold tuning or custom retraining (`scripts/retrain_v25.py`).

---

## Build & Run

```bash
cargo build --release
```

Run pointing at your local upstream server (e.g., port `8001`). When run from the repository root, `./models/deberta-v3-loop-v25` is auto-detected (otherwise it falls back to `~/.cache/sophia-gate/models/deberta-v3-loop-v25`):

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
- `SOPHIA_LOG_UNCERTAIN` (default **`false`**): Opt-in collector for borderline/intervention/high-revisit pairs written to `SOPHIA_HARD_PAIRS_PATH`. See the optional retraining section below.
- `--no-verifier`: Disable Stage-2 DeBERTa verifier and fall back to legacy Stage-1 cosine streak gating.

### Tuning Parameters & Presets
All flags also accept their matching `SOPHIA_*` environment variable.

#### Stage 1 — Candidate Filter & Block Splitting
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--stage1-sim-threshold` (`SOPHIA_STAGE1_SIM_THRESHOLD`) | `0.82` | Cosine threshold to invoke Stage 2. Higher = fewer verifier calls; lower = checks more blocks. |
| `--stage1-revisit-min` (`SOPHIA_STAGE1_REVISIT_MIN`) | `2` | Minimum revisits in the window before calling Stage 2. |
| `--history-window` (`SOPHIA_HISTORY_WINDOW`) | `25` | Sliding window size for non-adjacent cycles (`A → B → A → B`). |
| `--min-block-chars` / `--max-block-chars` | `60` / `500` | Min/max thought block length when splitting without discourse markers. |

#### Stage 2 — DeBERTa Loop Verifier
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--verifier-hit-threshold` (`SOPHIA_VERIFIER_HIT_THRESHOLD`) | `0.20` | `P(LOOP)` threshold counted as a cumulative hit. Higher = fewer false positives. |
| `--verifier-soft-threshold` (`SOPHIA_VERIFIER_SOFT_THRESHOLD`) | `0.59` | Single-block `P(LOOP)` threshold for immediate Soft Pivot. |
| `--verifier-soft-hits` (`SOPHIA_VERIFIER_SOFT_HITS`) | `2` | Cumulative hits needed for Soft Pivot. |
| `--verifier-hard-hits` (`SOPHIA_VERIFIER_HARD_HITS`) | `3` | Cumulative hits needed for Hard Escape (raised to at least `4` below `--early-hard-hits-blocks`). |
| `--early-hard-hits-blocks` (`SOPHIA_EARLY_HARD_HITS_BLOCKS`) | `20` | Block threshold below which verifier Hard Escape requires at least `4` hits (`0` disables). |
| `--verifier-hit-window` (`SOPHIA_VERIFIER_HIT_WINDOW`) | `10` | Sliding block window for cumulative hits (`0` = unbounded). Drops stale hits across long traces. |
| `--min-blocks-before-hard` (`SOPHIA_MIN_BLOCKS_BEFORE_HARD`) | `0` | Optional hard suppression before N blocks (`0` = disabled by default). |
| `--verifier-threads` (`SOPHIA_VERIFIER_THREADS`) | `4` | CPU intra-op threads for ONNX Runtime. |

*(Code-drafting blocks containing fences or ≥3 code lines are exempt from Stage-2 loop hits unless lexical Jaccard similarity is `>= 0.85`, avoiding false alarms when iterating on code drafts.)*

#### SafetyNet & Early Exit
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--safetynet-revisit` (`SOPHIA_SAFETYNET_REVISIT`) | `10` | Revisit count within the window that forces Hard Escape (with min prob). |
| `--safetynet-min-prob` (`SOPHIA_SAFETYNET_MIN_PROB`) | `0.15` | Minimum `P(LOOP)` required alongside `--safetynet-revisit` and `--safetynet-streak`. |
| `--safetynet-streak` (`SOPHIA_SAFETYNET_STREAK`) | `4` | Consecutive blocks `>= --sim-threshold` (`0.85`) that force Hard Escape (also requires `P(LOOP) >= --safetynet-min-prob`). |
| `--answer-convergence-trigger` (`SOPHIA_ANSWER_CONVERGENCE_TRIGGER`) | `3` | Consecutive identical explicit final answers (`\boxed{...}`, `final answer is ...`) within 15 blocks before early exit (`0` disables). |

#### Intervention & Budget
| Flag (`ENV`) | Default | Effect |
|---|---:|---|
| `--max-pivots` (`SOPHIA_MAX_PIVOTS`) | `0` | Soft Pivots allowed before Hard Escape (`0` jumps straight to Hard Escape — recommended default for Splash, whose `/v1/completions` strips `</think>` special tokens; set `1` only on upstreams that preserve `</think>`). |
| `--pivot-presence-penalty` (`SOPHIA_PIVOT_PRESENCE_PENALTY`) | `0.25` | `presence_penalty` floor applied during Soft Pivot continuation. |
| `--pivot-text` / `--escape-text` / `--escape-text-tools` | English default | Custom Soft Pivot, plain Hard Escape, and tool-turn Hard Escape prompt text (`--escape-text-tools` nudges agentic turns to invoke the next tool/action instead of concluding). |
| `--no-dynamic-budget` (`SOPHIA_DYNAMIC_BUDGET=false`) | auto-inject `true` | Disable automatic `thinking_token_budget` injection on OpenAI requests that omit it. |

##### Why Soft Pivot Is Disabled by Default on Splash
- Splash's `/v1/chat/completions` rejects assistant prefill, so mid-`<think>` continuation must go through `/v1/completions`.
- Splash's `/v1/completions` runs without a `chat_format` (`tags = ()`) and decodes with `skip_special_tokens=True`, silently stripping Qwen4 special tokens (`</think>`, `<tool_call>`, `</tool_call>`).
- Because `</think>` never appears in the continuation stream after a Soft Pivot, `sophia-gate` cannot detect where thinking ends: final answers and tool calls stay trapped inside `reasoning_content` / `thinking` with empty `content`, and already-finalized answers can be re-scored as thinking and falsely cut off mid-output.
- **Hard Escape** avoids this because `sophia-gate` appends `</think>\n` itself in the continuation prompt (`src/tool_parser.rs` also recovers Splash-stripped bare `<function=NAME>...</function>` tool calls using the request's declared tool whitelist, and `--escape-text-tools` nudges tool-using agents to invoke the next tool immediately rather than stopping with a summary).
- **Related options**:
  - **Soft Pivot** *(active only when `--max-pivots >= 1` on upstreams that preserve `</think>`)*:
    - `--max-pivots` (`SOPHIA_MAX_PIVOTS`, default `0`) — number of Soft Pivots before Hard Escape (`0` disables Soft Pivot).
    - `--verifier-soft-threshold` (`SOPHIA_VERIFIER_SOFT_THRESHOLD`, default `0.59`) — single-block `P(LOOP)` threshold for Soft Pivot.
    - `--verifier-soft-hits` (`SOPHIA_VERIFIER_SOFT_HITS`, default `2`) — cumulative hits within `--verifier-hit-window` for Soft Pivot.
    - `--pivot-text` (`SOPHIA_PIVOT_TEXT`) — redirection prompt injected inside `<think>`.
    - `--pivot-presence-penalty` (`SOPHIA_PIVOT_PRESENCE_PENALTY`, default `0.25`) — `presence_penalty` floor applied during Soft Pivot continuation.
  - **Hard Escape**:
    - `--escape-text` (`SOPHIA_ESCAPE_TEXT`) — continuation prefill ending in `</think>\n` for plain requests.
    - `--escape-text-tools` (`SOPHIA_ESCAPE_TEXT_TOOLS`) — continuation prefill ending in `</think>\n` for requests that declare `tools` (agentic turns).

#### Quick Presets
```bash
# Conservative (minimize interruptions on hard math/coding)
--verifier-hit-threshold 0.35 --verifier-hard-hits 4 --verifier-hit-window 25 --safetynet-revisit 12 --answer-convergence-trigger 0

# Aggressive (prioritize token and latency savings)
--verifier-hit-threshold 0.20 --verifier-hard-hits 2 --max-pivots 0
```

### Viewing Interventions in Claude Code CLI
`sophia-gate` injects notices like `[sophia-gate: soft pivot #1 (...), redirecting]` and `[sophia-gate: hard escape (...), finalizing]` directly into `thinking_delta` (visible with `Ctrl+O`). You can also tail the live log or read `sophia_traces.jsonl` from a `statusLine` script.

---

## Optional: Data Collection & Custom Retraining

**Both data collection and retraining are disabled by default.** Standard usage runs using **Rust + ONNX Runtime only** — no Python/PyTorch packages are required and hard-pair collection is **OFF (`--log-uncertain false`)**.

If you want to collect your own edge cases and train a custom verifier:

### 1. Enable Opt-In Hard-Pair Collection
Pass `--log-uncertain true` (or set `SOPHIA_LOG_UNCERTAIN=true`):

```bash
./target/release/sophia-gate \
  --listen 127.0.0.1:8000 \
  --upstream http://127.0.0.1:8001 \
  --verifier true \
  --verifier-model-dir ./models/deberta-v3-loop-v25 \
  --log-uncertain true \
  --hard-pairs-path ~/.cache/sophia-gate/sophia_hard_pairs.jsonl
```

This records local-only JSONL snapshots (`uncertain_band`, `intervention`, `high_rev_low_p`, and a 5% background sample) along with implicit feedback (`ok`, `client_aborted`, `rapid_retry_after_intervention`, `completed_after_intervention`). Note that these logs contain `<think>` text snippets — keep them private and do not commit them.

### 2. Install Optional Retraining Dependencies
```bash
pip install -r scripts/requirements-retrain.txt
```

### 3. Train a Custom INT8 ONNX Verifier
The repository includes a sanitized public base dataset at [`data/splits_v25_public.json`](data/splits_v25_public.json) (~4.2 MB):
- **`train`: `2,063` pairs** (`1,319` `PROGRESS`, `744` `LOOP`) — composed of `overthinking` / QwQ traces (`568`), `DeepSeek-R1` math (`550`), `s1K` science (`396`), `Bespoke-Stratos` coding (`342`), sanitized local Qwen4 dev traces (`159`, paths masked to `~`), and isolated Qwen4 AIME 2025 math pairs (`48`).
- **`val`: `174` / `test`: `168` / `ord50`: `50`** (frozen hold-out splits).
- **GPQA-Diamond and HealthBench traces are strictly excluded** to respect benchmark anti-contamination guidelines.

Because `scripts/retrain_v25.py` automatically falls back to `data/splits_v25_public.json`, external users only need **`200`** of their own labeled pairs (default `--threshold 200`; no huge zero-base dataset required):
- **Default mode (recommended, uses `data/splits_v25_public.json`)**: on the first run (no local PyTorch checkpoint yet), it trains `4` epochs from the public Hugging Face base (`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`, cleanly re-initialized binary head) on `2,063 + your_pairs × 2` (`ONNX Test AUC >= 0.78`, `CPU4T med <= 65 ms`), saves the PyTorch checkpoint, and deploys `model.onnx`. Subsequent runs automatically switch to fast `2`-epoch incremental updates with a regression guard (default cadence: every `200` new pairs).
- **Optional `--standalone` mode** (no bundled base data): requires minimum **`300`** labeled pairs (`>= 60` per class, **`500–1,000` recommended** for stable generalization) and freezes its own `standalone_splits.json`.

```bash
# Check how many new candidate pairs have been collected (default threshold: 200)
python3 scripts/retrain_v25.py --status

# Recommended: fine-tune on bundled public base + your 200 new pairs
python3 scripts/retrain_v25.py --deploy-dir ./models/deberta-v3-loop-v25

# Optional: pure-scratch training using only your own pairs (>=300 pairs, >=60 per class)
python3 scripts/retrain_v25.py --standalone --deploy-dir ./models/deberta-v3-loop-v25
```

Supported labeling modes (`--label-mode`):
- `interactive`: auto-labels high-confidence pairs and prompts you for borderline ones.
- `auto`: weak-supervision auto-labeling using implicit feedback and margin rules.
- `import`: merges pre-labeled pairs from `~/.cache/sophia-gate/sophia_hard_pairs_labeled.jsonl`.

Default mode uses the frozen `val`/`test` split in `data/splits_v25_public.json` (and `--standalone` creates its own stratified 80/10/10 split on its first run). Both modes freeze the embeddings and bottom 4 layers, export FP32 → dynamic INT8 ONNX, run latency and AUC checks, back up the previous model to `<deploy-dir>.prev`, and deploy the new `model.onnx`.

### 4. Delegating Labeling & Retraining to an AI Agent
Most users do not want to label pairs manually. Once you have collected enough pairs in `~/.cache/sophia-gate/sophia_hard_pairs.jsonl`, you can ask an AI coding agent (Claude Code, Codex, Cursor, etc.) to blind-label them, filter out low-quality samples, and run the retraining script for you. Example prompt:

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

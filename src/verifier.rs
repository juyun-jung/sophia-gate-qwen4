use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Value;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

pub const DEFAULT_MAX_LEN: usize = 512;

/// Inputs supplied to the Stage-2 DeBERTa-v3-xsmall v2.5 trajectory loop verifier.
#[derive(Debug, Clone)]
pub struct VerifyInput<'a> {
    pub sim_w25: f32,
    pub sim_prev: f32,
    pub st85_w10: usize,
    pub rev82_w25: usize,
    pub nnr_w25: f32,
    pub token_jaccard: f32,
    pub dist: usize,
    pub matched_text: &'a str,
    pub prev2_text: &'a str,
    pub prev1_text: &'a str,
    pub current_text: &'a str,
}

pub trait LoopVerifier: Send + Sync {
    /// Returns probability `P(LOOP)` in `[0.0, 1.0]`.
    fn score_loop(&self, input: &VerifyInput<'_>) -> Result<f32>;
}

/// Format `(ctx, cur)` identically to Python `format_pair_v25`:
///   ctx = "[sim={:.2} sp={:.2} st={} rev={} nnr={:.2} jac={:.2} dist={} len={}] [MATCHED] {ma}"
///         (+ " || [PREV2] {p2}" if non-empty) (+ " || [PREV1] {p1}" if non-empty)
///   cur = current_text with '\n' replaced by ' ', truncated to 400 chars
pub fn format_pair_fields(input: &VerifyInput<'_>) -> (String, String) {
    let lb = input.current_text.chars().count();
    let ma: String = input
        .matched_text
        .replace('\n', " ")
        .chars()
        .take(340)
        .collect();
    let p2: String = input
        .prev2_text
        .replace('\n', " ")
        .chars()
        .take(180)
        .collect();
    let p1: String = input
        .prev1_text
        .replace('\n', " ")
        .chars()
        .take(200)
        .collect();
    let mut ctx = format!(
        "[sim={:.2} sp={:.2} st={} rev={} nnr={:.2} jac={:.2} dist={} len={}] [MATCHED] {}",
        input.sim_w25,
        input.sim_prev,
        input.st85_w10,
        input.rev82_w25,
        input.nnr_w25,
        input.token_jaccard,
        input.dist,
        lb,
        ma
    );
    if !p2.is_empty() {
        ctx.push_str(" || [PREV2] ");
        ctx.push_str(&p2);
    }
    if !p1.is_empty() {
        ctx.push_str(" || [PREV1] ");
        ctx.push_str(&p1);
    }
    let cur: String = input
        .current_text
        .replace('\n', " ")
        .chars()
        .take(400)
        .collect();
    (ctx, cur)
}

#[inline]
pub fn softmax_p_loop(logit_progress: f32, logit_loop: f32) -> f32 {
    let m = logit_progress.max(logit_loop);
    let e0 = (logit_progress - m).exp();
    let e1 = (logit_loop - m).exp();
    let denom = e0 + e1;
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (e1 / denom).clamp(0.0, 1.0)
    }
}

/// CPU-only ONNX Runtime verifier running fine-tuned DeBERTa-v3-xsmall (`ft_tags_zerofp`).
pub struct OnnxDebertaVerifier {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    has_token_type_ids: bool,
    max_len: usize,
}

impl OnnxDebertaVerifier {
    pub fn load(model_dir: &Path, threads: usize) -> Result<Self> {
        let model_path = model_dir.join("model.onnx");
        let tok_path = model_dir.join("tokenizer.json");

        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            anyhow::anyhow!("failed to load verifier tokenizer {}: {e}", tok_path.display())
        })?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: DEFAULT_MAX_LEN,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| anyhow::anyhow!("failed to configure verifier truncation: {e}"))?;

        let threads = threads.max(1);
        let session = Session::builder()
            .context("failed to create ORT session builder")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .context("failed to set ORT graph optimization level")?
            .with_intra_threads(threads)
            .context("failed to set ORT intra-op threads")?
            .with_inter_threads(1)
            .context("failed to set ORT inter-op threads")?
            .commit_from_file(&model_path)
            .with_context(|| format!("failed to load verifier ONNX model {}", model_path.display()))?;

        let has_token_type_ids = session
            .inputs
            .iter()
            .any(|inp| inp.name == "token_type_ids");

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            has_token_type_ids,
            max_len: DEFAULT_MAX_LEN,
        })
    }

    pub fn score_pair_text(&self, ctx: &str, cur: &str) -> Result<f32> {
        let enc = self
            .tokenizer
            .encode((ctx, cur), true)
            .map_err(|e| anyhow::anyhow!("verifier tokenization failed: {e}"))?;

        let ids: Vec<i64> = enc
            .get_ids()
            .iter()
            .take(self.max_len)
            .map(|&v| v as i64)
            .collect();
        let mask: Vec<i64> = enc
            .get_attention_mask()
            .iter()
            .take(self.max_len)
            .map(|&v| v as i64)
            .collect();
        let seq_len = ids.len();
        if seq_len == 0 {
            return Ok(0.0);
        }

        let ids_arr = Array2::from_shape_vec((1, seq_len), ids)
            .context("failed to build input_ids array")?;
        let mask_arr = Array2::from_shape_vec((1, seq_len), mask)
            .context("failed to build attention_mask array")?;

        let session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("verifier session mutex poisoned"))?;

        let outputs = if self.has_token_type_ids {
            let type_ids: Vec<i64> = enc
                .get_type_ids()
                .iter()
                .take(seq_len)
                .map(|&v| v as i64)
                .collect();
            let type_arr = Array2::from_shape_vec((1, seq_len), type_ids)
                .context("failed to build token_type_ids array")?;
            let inputs = ort::inputs![
                "input_ids" => Value::from_array(ids_arr)?,
                "attention_mask" => Value::from_array(mask_arr)?,
                "token_type_ids" => Value::from_array(type_arr)?,
            ]
            .context("failed to build ORT verifier inputs")?;
            session.run(inputs).context("ORT verifier inference failed")?
        } else {
            let inputs = ort::inputs![
                "input_ids" => Value::from_array(ids_arr)?,
                "attention_mask" => Value::from_array(mask_arr)?,
            ]
            .context("failed to build ORT verifier inputs")?;
            session.run(inputs).context("ORT verifier inference failed")?
        };

        let (_shape, logits) = outputs[0]
            .try_extract_raw_tensor::<f32>()
            .context("failed to extract verifier logits tensor")?;
        if logits.len() < 2 {
            anyhow::bail!("unexpected verifier logits length: {}", logits.len());
        }
        Ok(softmax_p_loop(logits[0], logits[1]))
    }

    /// Expose raw token IDs for parity unit tests.
    #[cfg(test)]
    pub fn encode_ids(&self, ctx: &str, cur: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode((ctx, cur), true)
            .map_err(|e| anyhow::anyhow!("verifier tokenization failed: {e}"))?;
        Ok(enc.get_ids().iter().take(self.max_len).copied().collect())
    }
}

impl LoopVerifier for OnnxDebertaVerifier {
    fn score_loop(&self, input: &VerifyInput<'_>) -> Result<f32> {
        let (ctx, cur) = format_pair_fields(input);
        self.score_pair_text(&ctx, &cur)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_pair_fields_matching_python() {
        let input = VerifyInput {
            sim_w25: 0.876,
            sim_prev: 0.774,
            st85_w10: 2,
            rev82_w25: 3,
            nnr_w25: 0.0,
            token_jaccard: 0.351,
            dist: 4,
            matched_text: "line1\nline2",
            prev2_text: "p2a\np2b",
            prev1_text: "prev1\nprev2",
            current_text: "curr1\ncurr2",
        };
        let (ctx, cur) = format_pair_fields(&input);
        assert_eq!(
            ctx,
            "[sim=0.88 sp=0.77 st=2 rev=3 nnr=0.00 jac=0.35 dist=4 len=11] [MATCHED] line1 line2 || [PREV2] p2a p2b || [PREV1] prev1 prev2"
        );
        assert_eq!(cur, "curr1 curr2");

        let input_no_prev = VerifyInput {
            prev2_text: "",
            prev1_text: "",
            ..input
        };
        let (ctx2, _) = format_pair_fields(&input_no_prev);
        assert!(!ctx2.contains("[PREV2]"));
        assert!(!ctx2.contains("[PREV1]"));
    }

    #[test]
    fn softmax_is_stable_and_bounded() {
        let p_eq = softmax_p_loop(1.5, 1.5);
        assert!((p_eq - 0.5).abs() < 1e-6);
        let p_hi = softmax_p_loop(-50.0, 50.0);
        assert!(p_hi > 0.9999 && p_hi <= 1.0);
        let p_lo = softmax_p_loop(50.0, -50.0);
        assert!(p_lo >= 0.0 && p_lo < 0.0001);
    }

    #[test]
    fn onnx_verifier_matches_python_parity_samples() {
        let model_dir = std::env::var_os("SOPHIA_VERIFIER_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| std::path::PathBuf::from("."))
                    .join(".cache/sophia-gate/models/deberta-v3-loop-v25")
            });
        let Some(parity_path) = std::env::var_os("SOPHIA_PARITY_SAMPLES").map(std::path::PathBuf::from) else {
            eprintln!("skipping ONNX parity test (set SOPHIA_PARITY_SAMPLES to enable)");
            return;
        };
        if !model_dir.join("model.onnx").exists() || !parity_path.exists() {
            eprintln!("skipping ONNX parity test (model or parity_samples.json missing)");
            return;
        }
        let verifier = OnnxDebertaVerifier::load(&model_dir, 4).expect("load ONNX verifier");
        let raw = std::fs::read_to_string(&parity_path).expect("read parity_samples.json");
        let samples: Vec<serde_json::Value> =
            serde_json::from_str(&raw).expect("parse parity_samples.json");
        assert!(!samples.is_empty());

        for s in &samples {
            let ctx = s["ctx"].as_str().unwrap();
            let cur = s["cur"].as_str().unwrap();
            let p_py_onnx = s["p_loop_onnx"].as_f64().unwrap() as f32;
            let p_py_pt = s["p_loop_pt"].as_f64().unwrap() as f32;
            let expected_ids: Vec<u32> = s["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let got_ids = verifier.encode_ids(ctx, cur).expect("encode_ids");
            let t0 = std::time::Instant::now();
            let p_rust = verifier.score_pair_text(ctx, cur).expect("score_pair_text");
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let diff_onnx = (p_rust - p_py_onnx).abs();
            let diff_pt = (p_rust - p_py_pt).abs();
            eprintln!(
                "parity {}: ids_match={} (len {}/{}) | p_pt={:.6} p_py_onnx={:.6} p_rust={:.6} | diff_onnx={:.6} diff_pt={:.6} | {:.2}ms",
                s["pair_id"].as_str().unwrap_or("?"),
                got_ids == expected_ids,
                got_ids.len(),
                expected_ids.len(),
                p_py_pt,
                p_py_onnx,
                p_rust,
                diff_onnx,
                diff_pt,
                dt_ms
            );
            assert_eq!(
                got_ids,
                expected_ids,
                "tokenizer ID mismatch on {}",
                s["pair_id"].as_str().unwrap_or("?")
            );
            // Allow minor drift between Rust ort 2.0.0-rc.9 (ORT 1.20) and Python onnxruntime 1.32
            // dynamic INT8 MatMul rounding, which is largest near the steepest sigmoid slope (p≈0.5).
            assert!(
                diff_onnx < 0.05,
                "Rust vs Python ONNX mismatch: {diff_onnx} (rust={p_rust}, py_onnx={p_py_onnx})"
            );
        }
    }
}

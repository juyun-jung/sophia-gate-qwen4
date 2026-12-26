use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};

use crate::config::EmbedderKind;

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

pub fn build_embedder(kind: EmbedderKind, cache_dir: &Path) -> Result<Arc<dyn Embedder>> {
    match kind {
        EmbedderKind::Onnx => Ok(Arc::new(OnnxEmbedder::new(cache_dir)?)),
        EmbedderKind::Heuristic => Ok(Arc::new(HeuristicEmbedder::new())),
    }
}

/// CPU-only quantized INT8 all-MiniLM-L6-v2 via fastembed.
pub struct OnnxEmbedder {
    model: Mutex<TextEmbedding>,
}

impl OnnxEmbedder {
    pub fn new(cache_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(cache_dir)
            .with_context(|| format!("failed to create cache dir {}", cache_dir.display()))?;
        let opts = InitOptions::new(EmbeddingModel::AllMiniLML6V2Q)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(true);
        let model = TextEmbedding::try_new(opts)
            .context("failed to initialize fastembed AllMiniLML6V2Q ONNX model")?;
        Ok(Self {
            model: Mutex::new(model),
        })
    }
}

impl Embedder for OnnxEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX embedder mutex poisoned"))?;
        let mut out = model
            .embed(vec![text], None)
            .context("ONNX embedding inference failed")?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("ONNX embedder returned empty output"))
    }
}

/// Lightweight hashed word unigram + bigram + char 4-gram TF embedder (1024 dims, L2-normalized).
/// Zero model download, near-zero RAM; useful for testing and ultra-constrained fallback.
pub struct HeuristicEmbedder {
    dims: usize,
}

impl HeuristicEmbedder {
    pub fn new() -> Self {
        Self { dims: 1024 }
    }

    fn hash_add(vec: &mut [f32], key: &str, weight: f32) {
        // FNV-1a 64-bit hash
        let mut h: u64 = 0xcbf29ce484222325;
        for b in key.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h as usize) % vec.len();
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign * weight;
    }
}

impl Default for HeuristicEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Embedder for HeuristicEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut vec = vec![0.0f32; self.dims];
        let normalized: String = text
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
            .collect();
        let words: Vec<&str> = normalized.split_whitespace().collect();

        for w in &words {
            Self::hash_add(&mut vec, w, 1.0);
        }
        for pair in words.windows(2) {
            let bigram = format!("{}_{}", pair[0], pair[1]);
            Self::hash_add(&mut vec, &bigram, 0.8);
        }
        let compact: Vec<char> = normalized
            .chars()
            .filter(|c| *c != ' ')
            .collect();
        for gram in compact.windows(4) {
            let s: String = gram.iter().collect();
            Self::hash_add(&mut vec, &s, 0.35);
        }

        let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for x in &mut vec {
                *x /= norm;
            }
        }
        Ok(vec)
    }
}

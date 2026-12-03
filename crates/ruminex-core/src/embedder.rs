use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RuminexError};

pub const DEFAULT_EMBEDDING_DIM: usize = 256;

/// Pluggable embedding trait: built-in offline deterministic default + OpenAI-compatible HTTP
/// (OpenAI / Ollama / vLLM / LM Studio) + custom Rust/Python callbacks.
pub trait Embedder: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, text: &str) -> Result<Vec<f32>>;

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

/// Serializable configuration for built-in embedder providers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
pub enum EmbedderConfig {
    Local {
        #[serde(default = "default_dim")]
        dim: usize,
    },
    OpenaiCompatible {
        base_url: String,
        model: String,
        #[serde(default)]
        api_key: Option<String>,
        #[serde(default)]
        dim: Option<usize>,
    },
}

fn default_dim() -> usize {
    DEFAULT_EMBEDDING_DIM
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        EmbedderConfig::Local {
            dim: DEFAULT_EMBEDDING_DIM,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedderInfo {
    pub name: String,
    pub provider: String,
    pub dim: usize,
}

impl EmbedderConfig {
    pub fn build(&self) -> Result<Arc<dyn Embedder>> {
        match self {
            EmbedderConfig::Local { dim } => Ok(Arc::new(LocalDeterministicEmbedder::new(*dim))),
            EmbedderConfig::OpenaiCompatible {
                base_url,
                model,
                api_key,
                dim,
            } => {
                let emb = OpenAiCompatibleEmbedder::new(
                    base_url.clone(),
                    model.clone(),
                    api_key.clone(),
                    *dim,
                )?;
                Ok(Arc::new(emb))
            }
        }
    }
}

/// Offline, zero-dependency, 100% deterministic dense embedder using signed feature hashing
/// over word unigrams, word bigrams, and character 3-grams with sublinear TF scaling and L2 norm.
#[derive(Debug, Clone)]
pub struct LocalDeterministicEmbedder {
    dim: usize,
}

impl Default for LocalDeterministicEmbedder {
    fn default() -> Self {
        Self::new(DEFAULT_EMBEDDING_DIM)
    }
}

impl LocalDeterministicEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(32) }
    }
}

impl Embedder for LocalDeterministicEmbedder {
    fn name(&self) -> &str {
        "local-deterministic-v1"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut vec = vec![0.0f32; self.dim];
        let tokens = tokenize(text);
        if tokens.is_empty() {
            return Ok(vec);
        }

        let mut feature_counts: HashMap<String, (u32, f32)> = HashMap::new();

        for tok in &tokens {
            let entry = feature_counts
                .entry(format!("w:{tok}"))
                .or_insert((0, 1.0));
            entry.0 += 1;

            let padded = format!("^{tok}$");
            let chars: Vec<char> = padded.chars().collect();
            if chars.len() >= 3 {
                for win in chars.windows(3) {
                    let gram: String = win.iter().collect();
                    let g_entry = feature_counts
                        .entry(format!("c:{gram}"))
                        .or_insert((0, 0.35));
                    g_entry.0 += 1;
                }
            }
        }

        for pair in tokens.windows(2) {
            let entry = feature_counts
                .entry(format!("b:{}_{}", pair[0], pair[1]))
                .or_insert((0, 0.75));
            entry.0 += 1;
        }

        for (feat, (count, base_weight)) in feature_counts {
            let tf = 1.0 + (count as f32).ln();
            let weight = tf * base_weight;
            let hash = blake3::hash(feat.as_bytes());
            let b = hash.as_bytes();
            let idx = (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize) % self.dim;
            let sign = if (b[4] & 1) == 0 { 1.0f32 } else { -1.0f32 };
            vec[idx] += sign * weight;
        }

        l2_normalize(&mut vec);
        Ok(vec)
    }
}

/// OpenAI-compatible HTTP embedder working with OpenAI, Ollama (`/v1`), LM Studio, vLLM, and LiteLLM.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleEmbedder {
    endpoint: String,
    model: String,
    api_key: Option<String>,
    dim: usize,
    display_name: String,
}

#[derive(Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedItem>,
}

#[derive(Deserialize)]
struct OpenAiEmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

impl OpenAiCompatibleEmbedder {
    pub fn new(
        base_url: String,
        model: String,
        api_key: Option<String>,
        dim: Option<usize>,
    ) -> Result<Self> {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(RuminexError::InvalidInput(
                "embedder base_url must not be empty".to_string(),
            ));
        }
        if model.trim().is_empty() {
            return Err(RuminexError::InvalidInput(
                "embedder model must not be empty".to_string(),
            ));
        }
        let endpoint = if trimmed.ends_with("/embeddings") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/embeddings")
        };
        let display_name = format!("openai:{model}");

        let resolved_dim = match dim {
            Some(d) if d > 0 => d,
            _ => {
                // Probe once with a tiny token to infer embedding dimension automatically
                let probe = request_openai_embeddings(&endpoint, &model, api_key.as_deref(), &["probe"])?;
                probe
                    .first()
                    .map(|v| v.len())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        RuminexError::Internal(
                            "embedder probe returned empty vector".to_string(),
                        )
                    })?
            }
        };

        Ok(Self {
            endpoint,
            model,
            api_key,
            dim: resolved_dim,
            display_name,
        })
    }
}

impl Embedder for OpenAiCompatibleEmbedder {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[text])?;
        batch.pop().ok_or_else(|| {
            RuminexError::Internal("embedder returned empty batch".to_string())
        })
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut vecs =
            request_openai_embeddings(&self.endpoint, &self.model, self.api_key.as_deref(), texts)?;
        for v in &mut vecs {
            if v.len() != self.dim {
                return Err(RuminexError::InvalidInput(format!(
                    "embedder '{}' returned dim {}, expected {}",
                    self.display_name,
                    v.len(),
                    self.dim
                )));
            }
            l2_normalize(v);
        }
        Ok(vecs)
    }
}

fn request_openai_embeddings(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    texts: &[&str],
) -> Result<Vec<Vec<f32>>> {
    let mut req = ureq::post(endpoint).set("Content-Type", "application/json");
    if let Some(key) = api_key {
        if !key.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", key.trim()));
        }
    }
    let payload = serde_json::json!({
        "model": model,
        "input": texts,
    });
    let resp = req
        .send_json(payload)
        .map_err(|e| RuminexError::Internal(format!("embedding HTTP request failed: {e}")))?;
    let mut parsed: OpenAiEmbedResponse = resp
        .into_json()
        .map_err(|e| RuminexError::Internal(format!("invalid embedding JSON response: {e}")))?;
    parsed.data.sort_by_key(|item| item.index);
    if parsed.data.len() != texts.len() {
        return Err(RuminexError::Internal(format!(
            "embedder returned {} vectors for {} inputs",
            parsed.data.len(),
            texts.len()
        )));
    }
    Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::embedder::cosine_similarity;
use crate::error::{Result, RuminexError};

const VEC_MAGIC: [u8; 4] = *b"RMXV";
const VEC_HEADER_LEN: u64 = 16; // magic(4) + dim(4) + reserved(8)
const HNSW_M: usize = 12;
const HNSW_EF_CONSTRUCTION: usize = 48;
const HNSW_ACTIVATE_THRESHOLD: u64 = 256;

#[derive(Clone, Copy)]
struct ScoredSlot {
    sim: f32,
    slot: u64,
}

impl PartialEq for ScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot
    }
}
impl Eq for ScoredSlot {}
impl PartialOrd for ScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim
            .total_cmp(&other.sim)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

/// Pure-Rust, deterministic single-layer Navigable Small-World (NSW/HNSW-style) ANN graph
/// layered directly over the mmap float32 vector store for sub-millisecond search at scale.
#[derive(Default)]
struct AnnGraph {
    neighbors: Vec<Vec<u64>>,
    entry_points: Vec<u64>,
}

/// Per-bucket exact float32 vector store backed by an append-only file + mmap + ANN graph index.
pub struct BucketVectorStore {
    path: PathBuf,
    dim: usize,
    count: u64,
    file: File,
    mmap: Option<Mmap>,
    ann: AnnGraph,
}

impl BucketVectorStore {
    pub fn open(store_root: &Path, bucket: &str, dim: usize) -> Result<Self> {
        let bucket_dir = store_root
            .join("vectors")
            .join(bucket_dir_name(bucket));
        fs::create_dir_all(&bucket_dir)?;
        let path = bucket_dir.join("vectors.f32");

        let exists = path.exists();
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)?;

        let file_len = file.metadata()?.len();
        let count = if !exists || file_len == 0 {
            let mut header = [0u8; 16];
            header[0..4].copy_from_slice(&VEC_MAGIC);
            header[4..8].copy_from_slice(&(dim as u32).to_le_bytes());
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&header)?;
            file.sync_all()?;
            0u64
        } else {
            if file_len < VEC_HEADER_LEN {
                return Err(RuminexError::CorruptData(format!(
                    "truncated vector store header at {}",
                    path.display()
                )));
            }
            let mut header = [0u8; 16];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut header)?;
            if header[0..4] != VEC_MAGIC {
                return Err(RuminexError::CorruptData(format!(
                    "invalid vector store magic at {}",
                    path.display()
                )));
            }
            let stored_dim = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            if stored_dim != dim {
                return Err(RuminexError::CorruptData(format!(
                    "vector dim mismatch in {}: expected {dim}, found {stored_dim}",
                    path.display()
                )));
            }
            let row_bytes = (dim * 4) as u64;
            let data_bytes = file_len - VEC_HEADER_LEN;
            let valid_rows = data_bytes / row_bytes;
            let expected_len = VEC_HEADER_LEN + valid_rows * row_bytes;
            if expected_len != file_len {
                // Truncate any partial trailing vector from a crash
                file.set_len(expected_len)?;
                file.sync_all()?;
            }
            valid_rows
        };

        let mut store = Self {
            path,
            dim,
            count,
            file,
            mmap: None,
            ann: AnnGraph::default(),
        };
        store.refresh_mmap()?;
        if store.count > HNSW_ACTIVATE_THRESHOLD {
            store.rebuild_ann()?;
        }
        Ok(store)
    }

    /// Resets/truncates the vector store file to a new embedding dimension (used when switching embedders).
    pub fn reset(store_root: &Path, bucket: &str, new_dim: usize) -> Result<Self> {
        let bucket_dir = store_root
            .join("vectors")
            .join(bucket_dir_name(bucket));
        fs::create_dir_all(&bucket_dir)?;
        let path = bucket_dir.join("vectors.f32");
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Self::open(store_root, bucket, new_dim)
    }

    pub fn append_batch(&mut self, vectors: &[Vec<f32>]) -> Result<Vec<u64>> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }
        let mut slots = Vec::with_capacity(vectors.len());
        let row_bytes = self.dim * 4;
        let mut buf = Vec::with_capacity(vectors.len() * row_bytes);

        for vec in vectors {
            if vec.len() != self.dim {
                return Err(RuminexError::InvalidInput(format!(
                    "vector length {} does not match store dim {}",
                    vec.len(),
                    self.dim
                )));
            }
            slots.push(self.count);
            self.count += 1;
            for &val in vec {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }

        // Drop old mmap before growing file
        self.mmap = None;
        self.file.seek(SeekFrom::End(0))?;
        self.file.write_all(&buf)?;
        self.file.sync_all()?;
        self.refresh_mmap()?;

        if self.count > HNSW_ACTIVATE_THRESHOLD {
            if self.ann.neighbors.len() as u64 + slots.len() as u64 != self.count {
                self.rebuild_ann()?;
            } else {
                for (&slot, vec) in slots.iter().zip(vectors.iter()) {
                    self.insert_ann_node(slot, vec)?;
                }
            }
        }

        Ok(slots)
    }

    pub fn len(&self) -> u64 {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Approximate Nearest-Neighbor search using the navigable small-world graph when corpus > 256,
    /// falling back to exact linear scan for small buckets. Returns `(slot, cosine_sim)` sorted desc.
    pub fn search_ann(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: usize,
    ) -> Result<Vec<(u64, f32)>> {
        if self.count == 0 || top_k == 0 {
            return Ok(Vec::new());
        }
        if self.count <= HNSW_ACTIVATE_THRESHOLD || self.ann.neighbors.len() as u64 != self.count {
            let mut scored: Vec<(u64, f32)> = Vec::with_capacity(self.count as usize);
            for slot in 0..self.count {
                let v = self.get_vector(slot)?;
                scored.push((slot, cosine_similarity(query, &v)));
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(top_k);
            return Ok(scored);
        }

        let ef = ef_search.max(top_k).max(24);
        let mut visited: HashSet<u64> = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<ScoredSlot> = BinaryHeap::new();
        let mut results: Vec<(u64, f32)> = Vec::with_capacity(ef);

        for &ep in &self.ann.entry_points {
            if visited.insert(ep) {
                let v = self.get_vector(ep)?;
                let sim = cosine_similarity(query, &v);
                candidates.push(ScoredSlot { sim, slot: ep });
                results.push((ep, sim));
            }
        }

        let mut expansions = 0usize;
        let max_expansions = ef * 3;
        while let Some(cur) = candidates.pop() {
            expansions += 1;
            if expansions > max_expansions {
                break;
            }
            if let Some(adj) = self.ann.neighbors.get(cur.slot as usize) {
                for &nb in adj {
                    if visited.insert(nb) {
                        let v = self.get_vector(nb)?;
                        let sim = cosine_similarity(query, &v);
                        candidates.push(ScoredSlot { sim, slot: nb });
                        results.push((nb, sim));
                    }
                }
            }
        }

        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(top_k);
        Ok(results)
    }

    fn rebuild_ann(&mut self) -> Result<()> {
        self.ann = AnnGraph {
            neighbors: Vec::with_capacity(self.count as usize),
            entry_points: Vec::new(),
        };
        for slot in 0..self.count {
            let v = self.get_vector(slot)?;
            self.insert_ann_node(slot, &v)?;
        }
        Ok(())
    }

    fn insert_ann_node(&mut self, slot: u64, vec: &[f32]) -> Result<()> {
        let idx = slot as usize;
        if self.ann.neighbors.len() <= idx {
            self.ann.neighbors.resize_with(idx + 1, Vec::new);
        }
        if idx == 0 {
            self.ann.entry_points.push(0);
            return Ok(());
        }
        // Keep up to 8 evenly spaced entry hubs for multi-start navigation
        if self.ann.entry_points.len() < 8 || slot % 128 == 0 {
            if self.ann.entry_points.len() < 16 {
                self.ann.entry_points.push(slot);
            }
        }

        // Greedy beam search from entry hubs to find HNSW_M closest existing nodes
        let mut visited: HashSet<u64> = HashSet::with_capacity(HNSW_EF_CONSTRUCTION * 2);
        let mut heap: BinaryHeap<ScoredSlot> = BinaryHeap::new();
        let mut found: Vec<(u64, f32)> = Vec::with_capacity(HNSW_EF_CONSTRUCTION);

        for &ep in &self.ann.entry_points {
            if ep < slot && visited.insert(ep) {
                let ev = self.get_vector(ep)?;
                let sim = cosine_similarity(vec, &ev);
                heap.push(ScoredSlot { sim, slot: ep });
                found.push((ep, sim));
            }
        }

        let mut steps = 0usize;
        while let Some(cur) = heap.pop() {
            steps += 1;
            if steps > HNSW_EF_CONSTRUCTION {
                break;
            }
            if let Some(adj) = self.ann.neighbors.get(cur.slot as usize) {
                for &nb in adj {
                    if nb < slot && visited.insert(nb) {
                        let nv = self.get_vector(nb)?;
                        let sim = cosine_similarity(vec, &nv);
                        heap.push(ScoredSlot { sim, slot: nb });
                        found.push((nb, sim));
                    }
                }
            }
        }

        found.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let chosen: Vec<u64> = found.into_iter().take(HNSW_M).map(|(s, _)| s).collect();
        self.ann.neighbors[idx] = chosen.clone();
        for nb in chosen {
            let adj = &mut self.ann.neighbors[nb as usize];
            if !adj.contains(&slot) {
                adj.push(slot);
                if adj.len() > HNSW_M * 2 {
                    adj.remove(0);
                }
            }
        }
        Ok(())
    }

    pub fn get_vector(&self, slot: u64) -> Result<Vec<f32>> {
        if slot >= self.count {
            return Err(RuminexError::NotFound(format!(
                "vector slot {slot} out of bounds (count={})",
                self.count
            )));
        }
        let row_bytes = self.dim * 4;
        let offset = (VEC_HEADER_LEN + slot * row_bytes as u64) as usize;
        let end = offset + row_bytes;

        if let Some(ref mmap) = self.mmap {
            if end <= mmap.len() {
                let slice = &mmap[offset..end];
                let mut out = Vec::with_capacity(self.dim);
                for chunk in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                return Ok(out);
            }
        }

        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset as u64))?;
        let mut raw = vec![0u8; row_bytes];
        file.read_exact(&mut raw)?;
        let mut out = Vec::with_capacity(self.dim);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    fn refresh_mmap(&mut self) -> Result<()> {
        let len = self.file.metadata()?.len();
        if len > VEC_HEADER_LEN {
            // SAFETY: File is only appended to while `mmap` is dropped; we never mutate existing bytes.
            let map = unsafe { Mmap::map(&self.file)? };
            self.mmap = Some(map);
        } else {
            self.mmap = None;
        }
        Ok(())
    }
}

pub fn bucket_dir_name(bucket: &str) -> String {
    let hash = blake3::hash(bucket.as_bytes()).to_hex();
    format!("b_{}", &hash[..24])
}

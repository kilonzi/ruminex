use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{Result, RuminexError};

const VEC_MAGIC: [u8; 4] = *b"RMXV";
const VEC_HEADER_LEN: u64 = 16; // magic(4) + dim(4) + reserved(8)

/// Per-bucket exact float32 vector store backed by an append-only file + mmap for zero-copy reads.
pub struct BucketVectorStore {
    path: PathBuf,
    dim: usize,
    count: u64,
    file: File,
    mmap: Option<Mmap>,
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
        };
        store.refresh_mmap()?;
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

        Ok(slots)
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

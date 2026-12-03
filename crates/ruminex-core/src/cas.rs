use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RuminexError};

pub const PACK_MAGIC: [u8; 4] = *b"RMXC";
pub const PACK_HEADER_LEN: usize = 4 + 4 + 32; // magic + payload_len + blake3_hash
pub const DEFAULT_MAX_SEGMENT_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB per sealed pack segment

pub const CDC_MIN_CHUNK: usize = 16 * 1024;
pub const CDC_AVG_CHUNK: usize = 64 * 1024;
pub const CDC_MAX_CHUNK: usize = 256 * 1024;
const CDC_MASK_SMALL: u64 = 0x0000_0000_0001_FFFF; // stricter before avg (17 bits)
const CDC_MASK_LARGE: u64 = 0x0000_0000_0000_3FFF; // looser after avg (14 bits)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkLocation {
    pub segment_id: u32,
    pub offset: u64,
    pub byte_len: u32,
}

#[derive(Debug, Clone)]
pub struct RecoverySummary {
    pub active_segment_id: u32,
    pub active_offset: u64,
    pub truncated_bytes: u64,
    pub segments_scanned: usize,
}

#[derive(Debug, Clone)]
pub struct CasVerifySummary {
    pub segments_checked: usize,
    pub chunks_verified: usize,
    pub bytes_verified: u64,
    pub verified_locations: std::collections::HashMap<[u8; 32], ChunkLocation>,
    pub errors: Vec<String>,
}

fn gear_table() -> &'static [u64; 256] {
    static TABLE: OnceLock<[u64; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u64; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let hash = blake3::hash(&[i as u8, b'R', b'M', b'X']);
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&hash.as_bytes()[..8]);
            *slot = u64::from_le_bytes(bytes);
        }
        t
    })
}

/// FastCDC-style deterministic content-defined chunking returning `(offset, slice)` ranges.
pub fn chunk_bytes(data: &[u8]) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    if data.len() <= CDC_MIN_CHUNK {
        return vec![(0, data.len())];
    }

    let table = gear_table();
    let mut ranges = Vec::new();
    let mut start = 0usize;

    while start < data.len() {
        let remaining = data.len() - start;
        if remaining <= CDC_MIN_CHUNK {
            ranges.push((start, data.len()));
            break;
        }

        let limit = remaining.min(CDC_MAX_CHUNK);
        let normal_end = remaining.min(CDC_AVG_CHUNK);
        let slice = &data[start..start + limit];

        let mut fp: u64 = 0;
        let mut cut = limit;

        let mut i = CDC_MIN_CHUNK;
        while i < normal_end {
            fp = (fp << 1).wrapping_add(table[slice[i] as usize]);
            if (fp & CDC_MASK_SMALL) == 0 {
                cut = i + 1;
                break;
            }
            i += 1;
        }

        if cut == limit {
            while i < limit {
                fp = (fp << 1).wrapping_add(table[slice[i] as usize]);
                if (fp & CDC_MASK_LARGE) == 0 {
                    cut = i + 1;
                    break;
                }
                i += 1;
            }
        }

        ranges.push((start, start + cut));
        start += cut;
    }

    ranges
}

pub struct CasPackStore {
    segments_dir: PathBuf,
    max_segment_bytes: u64,
    active_segment_id: u32,
    active_offset: u64,
    active_file: File,
}

impl CasPackStore {
    pub fn open<F>(
        store_root: &Path,
        max_segment_bytes: u64,
        committed_end_for_segment: F,
    ) -> Result<(Self, RecoverySummary)>
    where
        F: Fn(u32) -> Result<u64>,
    {
        let segments_dir = store_root.join("cas").join("segments");
        fs::create_dir_all(&segments_dir)?;

        let mut seg_ids = list_segment_ids(&segments_dir)?;
        seg_ids.sort_unstable();

        let mut truncated_bytes = 0u64;
        let segments_scanned = seg_ids.len();

        let (active_segment_id, active_offset) = if let Some(&last_id) = seg_ids.last() {
            // Only truncate uncommitted tail bytes past the catalog's committed high-water mark.
            let last_path = segment_path(&segments_dir, last_id);
            let committed_floor = committed_end_for_segment(last_id)?;
            let (valid_len, trunc) = recover_tail_segment(&last_path, committed_floor)?;
            truncated_bytes = trunc;
            (last_id, valid_len)
        } else {
            let first_id = 1u32;
            let first_path = segment_path(&segments_dir, first_id);
            let f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&first_path)?;
            f.sync_all()?;
            (first_id, 0u64)
        };

        let active_path = segment_path(&segments_dir, active_segment_id);
        let mut active_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&active_path)?;
        active_file.seek(SeekFrom::Start(active_offset))?;

        let summary = RecoverySummary {
            active_segment_id,
            active_offset,
            truncated_bytes,
            segments_scanned,
        };

        Ok((
            Self {
                segments_dir,
                max_segment_bytes: max_segment_bytes.max(1024 * 1024),
                active_segment_id,
                active_offset,
                active_file,
            },
            summary,
        ))
    }

    pub fn append_chunk(&mut self, hash: &[u8; 32], payload: &[u8]) -> Result<ChunkLocation> {
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            RuminexError::InvalidInput("chunk payload exceeds u32::MAX".to_string())
        })?;
        let frame_len = PACK_HEADER_LEN as u64 + payload_len as u64;

        if self.active_offset > 0 && self.active_offset + frame_len > self.max_segment_bytes {
            self.rotate_segment()?;
        }

        let offset = self.active_offset;
        let mut header = [0u8; PACK_HEADER_LEN];
        header[0..4].copy_from_slice(&PACK_MAGIC);
        header[4..8].copy_from_slice(&payload_len.to_le_bytes());
        header[8..40].copy_from_slice(hash);

        self.active_file.seek(SeekFrom::Start(offset))?;
        self.active_file.write_all(&header)?;
        self.active_file.write_all(payload)?;
        self.active_offset += frame_len;

        Ok(ChunkLocation {
            segment_id: self.active_segment_id,
            offset,
            byte_len: payload_len,
        })
    }

    pub fn sync(&self) -> Result<()> {
        self.active_file.sync_all()?;
        Ok(())
    }

    pub fn read_chunk(&self, loc: ChunkLocation, expected_hash: &[u8; 32]) -> Result<Vec<u8>> {
        let path = segment_path(&self.segments_dir, loc.segment_id);
        let mut file = File::open(&path).map_err(|e| {
            RuminexError::CorruptData(format!(
                "missing pack segment {} for chunk: {e}",
                loc.segment_id
            ))
        })?;

        file.seek(SeekFrom::Start(loc.offset))?;
        let mut header = [0u8; PACK_HEADER_LEN];
        file.read_exact(&mut header).map_err(|e| {
            RuminexError::CorruptData(format!(
                "truncated chunk header in segment {} at {}: {e}",
                loc.segment_id, loc.offset
            ))
        })?;

        if header[0..4] != PACK_MAGIC {
            return Err(RuminexError::CorruptData(format!(
                "invalid pack magic in segment {} at {}",
                loc.segment_id, loc.offset
            )));
        }

        let len = u32::from_le_bytes(header[4..8].try_into().unwrap());
        if len != loc.byte_len {
            return Err(RuminexError::CorruptData(format!(
                "chunk length mismatch in segment {} at {}: expected {}, found {}",
                loc.segment_id, loc.offset, loc.byte_len, len
            )));
        }

        if &header[8..40] != expected_hash {
            return Err(RuminexError::CorruptData(format!(
                "chunk header hash mismatch in segment {} at {}",
                loc.segment_id, loc.offset
            )));
        }

        let mut payload = vec![0u8; len as usize];
        file.read_exact(&mut payload).map_err(|e| {
            RuminexError::CorruptData(format!(
                "truncated chunk payload in segment {} at {}: {e}",
                loc.segment_id, loc.offset
            ))
        })?;

        let actual = blake3::hash(&payload);
        if actual.as_bytes() != expected_hash {
            return Err(RuminexError::CorruptData(format!(
                "chunk blake3 checksum failure in segment {} at {}",
                loc.segment_id, loc.offset
            )));
        }

        Ok(payload)
    }

    pub fn segment_stats(&self) -> Result<(usize, u64)> {
        let ids = list_segment_ids(&self.segments_dir)?;
        let mut total_bytes = 0u64;
        for id in &ids {
            let meta = fs::metadata(segment_path(&self.segments_dir, *id))?;
            total_bytes += meta.len();
        }
        Ok((ids.len(), total_bytes))
    }

    pub fn verify_all_segments(&self) -> Result<CasVerifySummary> {
        let mut ids = list_segment_ids(&self.segments_dir)?;
        ids.sort_unstable();

        let mut chunks_verified = 0usize;
        let mut bytes_verified = 0u64;
        let mut verified_locations = std::collections::HashMap::new();
        let mut errors = Vec::new();

        for &id in &ids {
            let path = segment_path(&self.segments_dir, id);
            let mut file = File::open(&path)?;
            let file_len = file.metadata()?.len();
            let mut offset = 0u64;

            while offset < file_len {
                if file_len - offset < PACK_HEADER_LEN as u64 {
                    errors.push(format!(
                        "segment {id}: truncated header at offset {offset} (remaining {} bytes)",
                        file_len - offset
                    ));
                    break;
                }
                let mut header = [0u8; PACK_HEADER_LEN];
                file.read_exact(&mut header)?;
                if header[0..4] != PACK_MAGIC {
                    errors.push(format!("segment {id}: bad magic at offset {offset}"));
                    break;
                }
                let len = u32::from_le_bytes(header[4..8].try_into().unwrap());
                let frame_end = offset + PACK_HEADER_LEN as u64 + len as u64;
                if frame_end > file_len {
                    errors.push(format!(
                        "segment {id}: truncated payload at offset {offset} (declared {len} bytes)"
                    ));
                    break;
                }
                let mut payload = vec![0u8; len as usize];
                file.read_exact(&mut payload)?;
                let actual = blake3::hash(&payload);
                if actual.as_bytes() != &header[8..40] {
                    errors.push(format!(
                        "segment {id}: blake3 checksum mismatch at offset {offset}"
                    ));
                } else {
                    let mut hash = [0u8; 32];
                    hash.copy_from_slice(&header[8..40]);
                    verified_locations.insert(
                        hash,
                        ChunkLocation {
                            segment_id: id,
                            offset,
                            byte_len: len,
                        },
                    );
                    chunks_verified += 1;
                    bytes_verified += len as u64;
                }
                offset = frame_end;
            }
        }

        Ok(CasVerifySummary {
            segments_checked: ids.len(),
            chunks_verified,
            bytes_verified,
            verified_locations,
            errors,
        })
    }

    fn rotate_segment(&mut self) -> Result<()> {
        self.active_file.sync_all()?;
        self.active_segment_id += 1;
        self.active_offset = 0;
        let path = segment_path(&self.segments_dir, self.active_segment_id);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)?;
        file.sync_all()?;
        self.active_file = file;
        Ok(())
    }
}

fn segment_path(dir: &Path, id: u32) -> PathBuf {
    dir.join(format!("seg_{id:08}.pack"))
}

fn list_segment_ids(dir: &Path) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(rest) = name_str.strip_prefix("seg_") {
            if let Some(num) = rest.strip_suffix(".pack") {
                if let Ok(id) = num.parse::<u32>() {
                    ids.push(id);
                }
            }
        }
    }
    Ok(ids)
}

/// Scans the tail segment starting at `committed_floor` and truncates only uncommitted
/// torn/corrupted trailing frames left by a crash/SIGKILL. Committed bytes `< committed_floor`
/// are never silently truncated so real corruption is always detected by `verify()` and reads.
fn recover_tail_segment(path: &Path, committed_floor: u64) -> Result<(u64, u64)> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let file_len = file.metadata()?.len();
    if file_len <= committed_floor {
        return Ok((file_len, 0));
    }

    let mut offset = committed_floor;
    file.seek(SeekFrom::Start(offset))?;

    while offset < file_len {
        if file_len - offset < PACK_HEADER_LEN as u64 {
            break;
        }
        let mut header = [0u8; PACK_HEADER_LEN];
        file.read_exact(&mut header)?;
        if header[0..4] != PACK_MAGIC {
            break;
        }
        let len = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let frame_end = offset + PACK_HEADER_LEN as u64 + len as u64;
        if frame_end > file_len {
            break;
        }
        let mut payload = vec![0u8; len as usize];
        file.read_exact(&mut payload)?;
        let actual = blake3::hash(&payload);
        if actual.as_bytes() != &header[8..40] {
            break;
        }
        offset = frame_end;
    }

    let truncated = file_len - offset;
    if truncated > 0 {
        file.set_len(offset)?;
        file.sync_all()?;
    }

    Ok((offset, truncated))
}

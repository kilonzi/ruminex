use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use globset::{Glob, GlobSet, GlobSetBuilder};
use walkdir::WalkDir;

use crate::error::{Result, RuminexError};

/// Metadata about a single discoverable document inside an external storage source
/// (local folder, S3 prefix, GCS bucket, Azure container, or custom connector).
#[derive(Debug, Clone)]
pub struct SourceEntry {
    /// Logical key relative to the source root (e.g. `policies/billing.md`).
    pub key: String,
    /// Canonical URI pointing back to the original file (e.g. `file:///abs/path/policies/billing.md`, `s3://...`).
    pub source_uri: String,
    /// Size in bytes if reported by the listing operation.
    pub byte_len: u64,
}

/// Pluggable storage backend trait.
///
/// Built-in implementations:
/// - `LocalFolderConnector` (`file://` and bare local paths) — always enabled
/// - `CloudObjectStoreConnector` (`s3://`, `gs://`, `az://`) — enabled via Cargo features `s3`, `gcs`, `azure`, or `cloud`
///
/// Library consumers can also implement `StorageConnector` directly for custom backends
/// (SharePoint, Notion, Google Drive, R2, MinIO, etc.) and pass it to `MemoryStore::ingest_source_with_connector`.
pub trait StorageConnector: Send + Sync {
    fn scheme(&self) -> &'static str;

    fn list(
        &self,
        root_uri: &str,
        include_globs: &[String],
        exclude_globs: &[String],
    ) -> Result<Vec<SourceEntry>>;

    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>>;

    fn read_range(&self, uri: &str, byte_start: usize, byte_end: usize) -> Result<Vec<u8>> {
        let all = self.read_bytes(uri)?;
        let s = byte_start.min(all.len());
        let e = byte_end.min(all.len()).max(s);
        Ok(all[s..e].to_vec())
    }
}

/// Default ignored directory names when scanning local folders.
const DEFAULT_IGNORED_DIRS: &[&str] = &[
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".next",
    "dist",
    "build",
    "ruminex_store",
];

/// Parses a URI scheme (`file`, `s3`, `gs`, `az`, etc.). Bare filesystem paths resolve to `"file"`.
pub fn uri_scheme(uri: &str) -> &str {
    let trimmed = uri.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        if !scheme.is_empty() && !rest.is_empty() && scheme.chars().all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.') {
            return scheme;
        }
    }
    "file"
}

/// Converts a `file://...` URI or bare local path into a `PathBuf`.
pub fn uri_to_local_path(uri: &str) -> Result<PathBuf> {
    let trimmed = uri.trim();
    let raw = if let Some(rest) = trimmed.strip_prefix("file://") {
        rest
    } else if trimmed.contains("://") {
        return Err(RuminexError::InvalidInput(format!(
            "URI '{trimmed}' is not a local file:// path"
        )));
    } else {
        trimmed
    };
    if raw.is_empty() {
        return Err(RuminexError::InvalidInput("source path cannot be empty".into()));
    }
    Ok(PathBuf::from(raw))
}

/// Canonicalizes a local filesystem path into a `file:///...` URI.
pub fn local_path_to_uri(path: &Path) -> String {
    let abs = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", abs.to_string_lossy())
}

fn build_globset(patterns: &[String]) -> Result<Option<GlobSet>> {
    if patterns.is_empty() {
        return Ok(None);
    }
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let p = pat.trim();
        if p.is_empty() {
            continue;
        }
        let glob = Glob::new(p).map_err(|e| {
            RuminexError::InvalidInput(format!("invalid glob pattern '{p}': {e}"))
        })?;
        builder.add(glob);
    }
    let gs = builder
        .build()
        .map_err(|e| RuminexError::InvalidInput(format!("failed to compile globs: {e}")))?;
    Ok(Some(gs))
}

/// Zero-copy local folder connector (`file://` or bare path).
#[derive(Debug, Default, Clone)]
pub struct LocalFolderConnector;

impl StorageConnector for LocalFolderConnector {
    fn scheme(&self) -> &'static str {
        "file"
    }

    fn list(
        &self,
        root_uri: &str,
        include_globs: &[String],
        exclude_globs: &[String],
    ) -> Result<Vec<SourceEntry>> {
        let root_path = uri_to_local_path(root_uri)?;
        if !root_path.exists() {
            return Err(RuminexError::NotFound(format!(
                "source path does not exist: {}",
                root_path.display()
            )));
        }

        let include_set = build_globset(include_globs)?;
        let exclude_set = build_globset(exclude_globs)?;

        // Support pointing directly at a single file as well as a folder.
        if root_path.is_file() {
            let key = root_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "document".to_string());
            let meta = std::fs::metadata(&root_path)?;
            return Ok(vec![SourceEntry {
                key,
                source_uri: local_path_to_uri(&root_path),
                byte_len: meta.len(),
            }]);
        }

        let abs_root = root_path
            .canonicalize()
            .unwrap_or_else(|_| root_path.clone());
        let mut entries = Vec::new();

        let walker = WalkDir::new(&abs_root).follow_links(false).into_iter().filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if let Some(name) = e.file_name().to_str() {
                if e.file_type().is_dir() {
                    if name.starts_with('.') || DEFAULT_IGNORED_DIRS.contains(&name) {
                        return false;
                    }
                } else if name.starts_with('.') {
                    return false;
                }
            }
            true
        });

        for entry in walker.flatten() {
            if !entry.file_type().is_file() {
                continue;
            }
            let abs = entry.path();
            let rel = match abs.strip_prefix(&abs_root) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let key = rel.to_string_lossy().replace('\\', "/");
            if key.is_empty() {
                continue;
            }
            if let Some(ref inc) = include_set {
                if !inc.is_match(&key) {
                    continue;
                }
            }
            if let Some(ref exc) = exclude_set {
                if exc.is_match(&key) {
                    continue;
                }
            }
            let byte_len = entry.metadata().map(|m| m.len()).unwrap_or(0);
            entries.push(SourceEntry {
                key,
                source_uri: local_path_to_uri(abs),
                byte_len,
            });
        }

        entries.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(entries)
    }

    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        let path = uri_to_local_path(uri)?;
        if !path.exists() {
            return Err(RuminexError::NotFound(format!(
                "referenced source file not found: {}",
                path.display()
            )));
        }
        Ok(std::fs::read(&path)?)
    }

    fn read_range(&self, uri: &str, byte_start: usize, byte_end: usize) -> Result<Vec<u8>> {
        let path = uri_to_local_path(uri)?;
        if !path.exists() {
            return Err(RuminexError::NotFound(format!(
                "referenced source file not found: {}",
                path.display()
            )));
        }
        let mut f = File::open(&path)?;
        let len = f.metadata()?.len() as usize;
        let s = byte_start.min(len);
        let e = byte_end.min(len).max(s);
        f.seek(SeekFrom::Start(s as u64))?;
        let mut buf = vec![0u8; e - s];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Resolves the appropriate built-in `StorageConnector` for a URI (`file://`, `s3://`, `gs://`, `az://`).
pub fn connector_for_uri(uri: &str) -> Result<Box<dyn StorageConnector>> {
    match uri_scheme(uri) {
        "file" => Ok(Box::new(LocalFolderConnector)),
        scheme @ ("s3" | "gs" | "gcs" | "az" | "abfs") => {
            #[cfg(any(feature = "s3", feature = "gcs", feature = "azure"))]
            {
                return Ok(Box::new(cloud::CloudObjectStoreConnector::new(scheme)?));
            }
            #[cfg(not(any(feature = "s3", feature = "gcs", feature = "azure")))]
            {
                Err(RuminexError::InvalidInput(format!(
                    "cloud connector '{scheme}://' requires building ruminex-core with Cargo feature `--features {feat}` (or `--features cloud`), or passing a custom `StorageConnector` in Rust",
                    feat = match scheme {
                        "s3" => "s3",
                        "gs" | "gcs" => "gcs",
                        _ => "azure",
                    }
                )))
            }
        }
        other => Err(RuminexError::InvalidInput(format!(
            "unsupported storage URI scheme '{other}://'; expected file://, s3://, gs://, or az://"
        ))),
    }
}

/// Convenience helper for reading bytes from any supported source URI.
pub fn read_source_uri_bytes(uri: &str) -> Result<Vec<u8>> {
    connector_for_uri(uri)?.read_bytes(uri)
}

/// Convenience helper for reading an exact byte range from any supported source URI.
pub fn read_source_uri_range(uri: &str, byte_start: usize, byte_end: usize) -> Result<Vec<u8>> {
    connector_for_uri(uri)?.read_range(uri, byte_start, byte_end)
}

#[cfg(any(feature = "s3", feature = "gcs", feature = "azure"))]
mod cloud {
    use super::*;
    use futures::TryStreamExt;
    use object_store::path::Path as ObjPath;
    use object_store::ObjectStore;

    pub struct CloudObjectStoreConnector {
        scheme: &'static str,
    }

    impl CloudObjectStoreConnector {
        pub fn new(scheme: &str) -> Result<Self> {
            let s = match scheme {
                "s3" => "s3",
                "gs" | "gcs" => "gs",
                "az" | "abfs" => "az",
                _ => {
                    return Err(RuminexError::InvalidInput(format!(
                        "unsupported cloud scheme '{scheme}'"
                    )))
                }
            };
            Ok(Self { scheme: s })
        }

        fn parse_bucket_prefix(uri: &str) -> Result<(String, String, String)> {
            let (scheme, rest) = uri.split_once("://").ok_or_else(|| {
                RuminexError::InvalidInput(format!("invalid cloud URI '{uri}'"))
            })?;
            let (bucket, prefix) = match rest.split_once('/') {
                Some((b, p)) => (b.to_string(), p.trim_start_matches('/').to_string()),
                None => (rest.to_string(), String::new()),
            };
            if bucket.is_empty() {
                return Err(RuminexError::InvalidInput(format!(
                    "missing bucket/container in URI '{uri}'"
                )));
            }
            Ok((scheme.to_string(), bucket, prefix))
        }

        fn build_store(scheme: &str, bucket: &str) -> Result<Box<dyn ObjectStore>> {
            match scheme {
                #[cfg(feature = "s3")]
                "s3" => {
                    let s = object_store::aws::AmazonS3Builder::from_env()
                        .with_bucket_name(bucket)
                        .build()
                        .map_err(|e| RuminexError::InvalidInput(format!("S3 config error: {e}")))?;
                    Ok(Box::new(s))
                }
                #[cfg(feature = "gcs")]
                "gs" | "gcs" => {
                    let s = object_store::gcp::GoogleCloudStorageBuilder::from_env()
                        .with_bucket_name(bucket)
                        .build()
                        .map_err(|e| RuminexError::InvalidInput(format!("GCS config error: {e}")))?;
                    Ok(Box::new(s))
                }
                #[cfg(feature = "azure")]
                "az" | "abfs" => {
                    let s = object_store::azure::MicrosoftAzureBuilder::from_env()
                        .with_container_name(bucket)
                        .build()
                        .map_err(|e| {
                            RuminexError::InvalidInput(format!("Azure config error: {e}"))
                        })?;
                    Ok(Box::new(s))
                }
                other => Err(RuminexError::InvalidInput(format!(
                    "cloud feature for '{other}://' is not enabled in this build"
                ))),
            }
        }
    }

    impl StorageConnector for CloudObjectStoreConnector {
        fn scheme(&self) -> &'static str {
            self.scheme
        }

        fn list(
            &self,
            root_uri: &str,
            include_globs: &[String],
            exclude_globs: &[String],
        ) -> Result<Vec<SourceEntry>> {
            let (scheme, bucket, prefix) = Self::parse_bucket_prefix(root_uri)?;
            let store = Self::build_store(&scheme, &bucket)?;
            let include_set = build_globset(include_globs)?;
            let exclude_set = build_globset(exclude_globs)?;

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| RuminexError::InvalidInput(format!("runtime error: {e}")))?;

            let prefix_path = if prefix.is_empty() {
                None
            } else {
                Some(ObjPath::from(prefix.as_str()))
            };

            let metas: Vec<object_store::ObjectMeta> = rt
                .block_on(async { store.list(prefix_path.as_ref()).try_collect().await })
                .map_err(|e| RuminexError::InvalidInput(format!("cloud list failed: {e}")))?;

            let mut entries = Vec::new();
            let trim_prefix = if prefix.is_empty() {
                String::new()
            } else {
                format!("{}/", prefix.trim_end_matches('/'))
            };
            for m in metas {
                let full_key = m.location.to_string();
                let rel_key = full_key
                    .strip_prefix(&trim_prefix)
                    .unwrap_or(&full_key)
                    .to_string();
                if rel_key.is_empty() || rel_key.ends_with('/') {
                    continue;
                }
                if let Some(ref inc) = include_set {
                    if !inc.is_match(&rel_key) {
                        continue;
                    }
                }
                if let Some(ref exc) = exclude_set {
                    if exc.is_match(&rel_key) {
                        continue;
                    }
                }
                entries.push(SourceEntry {
                    key: rel_key,
                    source_uri: format!("{scheme}://{bucket}/{full_key}"),
                    byte_len: m.size as u64,
                });
            }
            entries.sort_by(|a, b| a.key.cmp(&b.key));
            Ok(entries)
        }

        fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
            let (scheme, bucket, key) = Self::parse_bucket_prefix(uri)?;
            let store = Self::build_store(&scheme, &bucket)?;
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| RuminexError::InvalidInput(format!("runtime error: {e}")))?;
            let path = ObjPath::from(key.as_str());
            let bytes = rt
                .block_on(async {
                    let res = store.get(&path).await?;
                    res.bytes().await
                })
                .map_err(|e| RuminexError::InvalidInput(format!("cloud read failed: {e}")))?;
            Ok(bytes.to_vec())
        }

        fn read_range(&self, uri: &str, byte_start: usize, byte_end: usize) -> Result<Vec<u8>> {
            let (scheme, bucket, key) = Self::parse_bucket_prefix(uri)?;
            let store = Self::build_store(&scheme, &bucket)?;
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| RuminexError::InvalidInput(format!("runtime error: {e}")))?;
            let path = ObjPath::from(key.as_str());
            let bytes = rt
                .block_on(async { store.get_range(&path, byte_start..byte_end).await })
                .map_err(|e| RuminexError::InvalidInput(format!("cloud range read failed: {e}")))?;
            Ok(bytes.to_vec())
        }
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use ruminex_core::{
    embedder::l2_normalize, CreateDerivedMemoryRequest, Embedder, EmbedderConfig, MemoryStore,
    Metadata, RecallOptions, ReplaySuiteEntry, RuminationOptions, RuminexError, SchemaQueryOptions,
    SchemaRegistration,
};

struct PyCallableEmbedder {
    name: String,
    dim: usize,
    callable: Py<PyAny>,
}

impl Embedder for PyCallableEmbedder {
    fn name(&self) -> &str {
        &self.name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> ruminex_core::Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[text])?;
        batch.pop().ok_or_else(|| {
            RuminexError::Internal("python embedder returned empty batch".to_string())
        })
    }

    fn embed_batch(&self, texts: &[&str]) -> ruminex_core::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let owned: Vec<String> = texts.iter().map(|t| (*t).to_string()).collect();
        Python::attach(|py| {
            let res = self
                .callable
                .call1(py, (owned,))
                .map_err(|e| RuminexError::Internal(format!("python embedder raised: {e}")))?;
            let mut vecs: Vec<Vec<f32>> = res.extract(py).map_err(|e| {
                RuminexError::InvalidInput(format!(
                    "python embedder must return list[list[float]]: {e}"
                ))
            })?;
            if vecs.len() != texts.len() {
                return Err(RuminexError::InvalidInput(format!(
                    "python embedder returned {} vectors for {} inputs",
                    vecs.len(),
                    texts.len()
                )));
            }
            for v in &mut vecs {
                if v.len() != self.dim {
                    return Err(RuminexError::InvalidInput(format!(
                        "python embedder returned dim {}, expected {}",
                        v.len(),
                        self.dim
                    )));
                }
                l2_normalize(v);
            }
            Ok(vecs)
        })
    }
}

create_exception!(_ruminex, PyRuminexError, PyException);
create_exception!(_ruminex, PyNotFoundError, PyRuminexError);
create_exception!(_ruminex, PyCorruptDataError, PyRuminexError);
create_exception!(_ruminex, PyInvalidInputError, PyRuminexError);

fn map_err(err: RuminexError) -> PyErr {
    match err {
        RuminexError::NotFound(msg) => PyNotFoundError::new_err(msg),
        RuminexError::CorruptData(msg) => PyCorruptDataError::new_err(msg),
        RuminexError::InvalidInput(msg) => PyInvalidInputError::new_err(msg),
        other => PyRuminexError::new_err(other.to_string()),
    }
}

#[pyclass(name = "_NativeStore")]
struct NativeStore {
    inner: Arc<MemoryStore>,
}

#[pymethods]
impl NativeStore {
    #[staticmethod]
    fn init(py: Python<'_>, path: String) -> PyResult<Self> {
        let store = py.detach(|| MemoryStore::init(&path)).map_err(map_err)?;
        Ok(Self {
            inner: Arc::new(store),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, create_if_missing = true, embedder_config_json = None, embedder_fn = None, embedder_name = None, embedding_dim = None))]
    fn open(
        py: Python<'_>,
        path: String,
        create_if_missing: bool,
        embedder_config_json: Option<String>,
        embedder_fn: Option<Py<PyAny>>,
        embedder_name: Option<String>,
        embedding_dim: Option<usize>,
    ) -> PyResult<Self> {
        let custom_embedder: Option<Arc<dyn Embedder>> = if let Some(callable) = embedder_fn {
            let dim = embedding_dim.ok_or_else(|| {
                PyInvalidInputError::new_err(
                    "embedding_dim is required when passing a custom Python embedder callable",
                )
            })?;
            let name = embedder_name.unwrap_or_else(|| "python-custom".to_string());
            Some(Arc::new(PyCallableEmbedder {
                name,
                dim,
                callable,
            }))
        } else if let Some(cfg_json) = embedder_config_json {
            let cfg: EmbedderConfig =
                serde_json::from_str(&cfg_json).map_err(|e| PyInvalidInputError::new_err(e.to_string()))?;
            let built = py.detach(move || cfg.build()).map_err(map_err)?;
            Some(built)
        } else {
            None
        };

        let store = py
            .detach(move || match custom_embedder {
                Some(emb) => {
                    if create_if_missing {
                        MemoryStore::open_or_create_with_embedder(&path, emb)
                    } else {
                        MemoryStore::open_with_embedder(&path, emb)
                    }
                }
                None => {
                    if create_if_missing {
                        MemoryStore::open_or_create(&path)
                    } else {
                        MemoryStore::open(&path)
                    }
                }
            })
            .map_err(map_err)?;
        Ok(Self {
            inner: Arc::new(store),
        })
    }

    fn embedder_info(&self) -> PyResult<String> {
        let info = self.inner.embedder_info();
        serde_json::to_string(&info).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (embedder_config_json = None, embedder_fn = None, embedder_name = None, embedding_dim = None, reembed = true))]
    fn set_embedder(
        &self,
        py: Python<'_>,
        embedder_config_json: Option<String>,
        embedder_fn: Option<Py<PyAny>>,
        embedder_name: Option<String>,
        embedding_dim: Option<usize>,
        reembed: bool,
    ) -> PyResult<String> {
        let new_emb: Arc<dyn Embedder> = if let Some(callable) = embedder_fn {
            let dim = embedding_dim.ok_or_else(|| {
                PyInvalidInputError::new_err(
                    "embedding_dim is required when passing a custom Python embedder callable",
                )
            })?;
            let name = embedder_name.unwrap_or_else(|| "python-custom".to_string());
            Arc::new(PyCallableEmbedder {
                name,
                dim,
                callable,
            })
        } else if let Some(cfg_json) = embedder_config_json {
            let cfg: EmbedderConfig =
                serde_json::from_str(&cfg_json).map_err(|e| PyInvalidInputError::new_err(e.to_string()))?;
            py.detach(move || cfg.build()).map_err(map_err)?
        } else {
            return Err(PyInvalidInputError::new_err(
                "must pass either embedder_config_json or embedder_fn",
            ));
        };

        let store = Arc::clone(&self.inner);
        let info = py
            .detach(move || store.set_embedder(new_emb, reembed))
            .map_err(map_err)?;
        serde_json::to_string(&info).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn put_object(
        &self,
        py: Python<'_>,
        bucket: String,
        key: String,
        data: &[u8],
        metadata_json: String,
        index_now: bool,
    ) -> PyResult<String> {
        let owned = data.to_vec();
        let store = Arc::clone(&self.inner);
        let ver = py
            .detach(move || -> ruminex_core::Result<_> {
                let meta: Metadata =
                    serde_json::from_str::<BTreeMap<String, String>>(&metadata_json)?;
                store.put_object(&bucket, &key, &owned, meta, index_now)
            })
            .map_err(map_err)?;
        serde_json::to_string(&ver).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn delete_object(&self, py: Python<'_>, bucket: String, key: String) -> PyResult<(String, usize)> {
        let store = Arc::clone(&self.inner);
        py.detach(move || store.delete_object(&bucket, &key))
            .map_err(map_err)
    }

    #[pyo3(signature = (bucket, key, version_id = None))]
    fn get_object(
        &self,
        py: Python<'_>,
        bucket: String,
        key: String,
        version_id: Option<String>,
    ) -> PyResult<(String, Py<PyBytes>)> {
        let store = Arc::clone(&self.inner);
        let (ver, bytes) = py
            .detach(move || store.get_object(&bucket, &key, version_id.as_deref()))
            .map_err(map_err)?;
        let ver_json =
            serde_json::to_string(&ver).map_err(|e| PyRuminexError::new_err(e.to_string()))?;
        let py_bytes = PyBytes::new(py, &bytes).unbind();
        Ok((ver_json, py_bytes))
    }

    #[pyo3(signature = (bucket, key, version_id = None))]
    fn get_index_status(
        &self,
        py: Python<'_>,
        bucket: String,
        key: String,
        version_id: Option<String>,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let info = py
            .detach(move || store.get_index_status(&bucket, &key, version_id.as_deref()))
            .map_err(map_err)?;
        serde_json::to_string(&info).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (bucket, key, version_id = None))]
    fn get_spans(
        &self,
        py: Python<'_>,
        bucket: String,
        key: String,
        version_id: Option<String>,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let spans = py
            .detach(move || store.get_spans(&bucket, &key, version_id.as_deref()))
            .map_err(map_err)?;
        serde_json::to_string(&spans).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (bucket = None))]
    fn index_pending(&self, py: Python<'_>, bucket: Option<String>) -> PyResult<usize> {
        let store = Arc::clone(&self.inner);
        py.detach(move || store.index_pending(bucket.as_deref()))
            .map_err(map_err)
    }

    fn recall(&self, py: Python<'_>, options_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let resp = py
            .detach(move || -> ruminex_core::Result<_> {
                let opts: RecallOptions = serde_json::from_str(&options_json)?;
                store.recall(opts)
            })
            .map_err(map_err)?;
        serde_json::to_string(&resp).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn register_schema(&self, py: Python<'_>, reg_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let def = py
            .detach(move || -> ruminex_core::Result<_> {
                let reg: SchemaRegistration = serde_json::from_str(&reg_json)?;
                store.register_schema(reg)
            })
            .map_err(map_err)?;
        serde_json::to_string(&def).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn query_with_schema(&self, py: Python<'_>, opts_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let res = py
            .detach(move || -> ruminex_core::Result<_> {
                let opts: SchemaQueryOptions = serde_json::from_str(&opts_json)?;
                store.query_with_schema(opts)
            })
            .map_err(map_err)?;
        serde_json::to_string(&res).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn create_derived_memory(&self, py: Python<'_>, req_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let mem = py
            .detach(move || -> ruminex_core::Result<_> {
                let req: CreateDerivedMemoryRequest = serde_json::from_str(&req_json)?;
                store.create_derived_memory(req)
            })
            .map_err(map_err)?;
        serde_json::to_string(&mem).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_memories(
        &self,
        py: Python<'_>,
        bucket: String,
        include_retired: bool,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let mems = py
            .detach(move || store.list_memories(&bucket, include_retired))
            .map_err(map_err)?;
        serde_json::to_string(&mems).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn retire_memory(&self, py: Python<'_>, bucket: String, memory_id: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let mem = py
            .detach(move || store.retire_memory(&bucket, &memory_id))
            .map_err(map_err)?;
        serde_json::to_string(&mem).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_candidates(&self, py: Python<'_>, bucket: String, limit: usize) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let cands = py
            .detach(move || store.list_candidates(&bucket, limit))
            .map_err(map_err)?;
        serde_json::to_string(&cands).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (memory_id, bucket = None))]
    fn get_lineage(
        &self,
        py: Python<'_>,
        memory_id: String,
        bucket: Option<String>,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let view = py
            .detach(move || store.get_lineage(bucket.as_deref(), &memory_id))
            .map_err(map_err)?;
        serde_json::to_string(&view).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn ruminate(&self, py: Python<'_>, opts_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let run = py
            .detach(move || -> ruminex_core::Result<_> {
                let opts: RuminationOptions = serde_json::from_str(&opts_json)?;
                store.ruminate(opts)
            })
            .map_err(map_err)?;
        serde_json::to_string(&run).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (suite_path, bucket = None))]
    fn record_replay_suite(
        &self,
        py: Python<'_>,
        suite_path: String,
        bucket: Option<String>,
    ) -> PyResult<usize> {
        let store = Arc::clone(&self.inner);
        py.detach(move || store.record_replay_suite(bucket.as_deref(), &suite_path))
            .map_err(map_err)
    }

    fn replay_run(&self, py: Python<'_>, suite_path: String, epoch: u64) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let report = py
            .detach(move || -> ruminex_core::Result<_> {
                let entries = MemoryStore::load_replay_suite(&suite_path)?;
                store.replay_run(&entries, epoch)
            })
            .map_err(map_err)?;
        serde_json::to_string(&report).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (baseline_epoch, target_epoch, bucket = None, suite_json = None))]
    fn replay_diff(
        &self,
        py: Python<'_>,
        baseline_epoch: u64,
        target_epoch: u64,
        bucket: Option<String>,
        suite_json: Option<String>,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let diff = py
            .detach(move || -> ruminex_core::Result<_> {
                let suite: Option<Vec<ReplaySuiteEntry>> = match suite_json {
                    Some(s) => Some(serde_json::from_str(&s)?),
                    None => None,
                };
                store.replay_diff(
                    baseline_epoch,
                    target_epoch,
                    bucket.as_deref(),
                    suite.as_deref(),
                )
            })
            .map_err(map_err)?;
        serde_json::to_string(&diff).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_epochs(&self, py: Python<'_>) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let epochs = py.detach(move || store.list_epochs()).map_err(map_err)?;
        serde_json::to_string(&epochs).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_objects(&self, py: Python<'_>, bucket: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let objs = py
            .detach(move || store.list_objects(&bucket))
            .map_err(map_err)?;
        serde_json::to_string(&objs).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_schemas(&self, py: Python<'_>, bucket: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let schemas = py
            .detach(move || store.list_schemas(&bucket))
            .map_err(map_err)?;
        serde_json::to_string(&schemas).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn expand_span(
        &self,
        py: Python<'_>,
        bucket: String,
        key: String,
        version_id: String,
        span_id: String,
        before: usize,
        after: usize,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let win = py
            .detach(move || store.expand_span(&bucket, &key, &version_id, &span_id, before, after))
            .map_err(map_err)?;
        serde_json::to_string(&win).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn neighbors(
        &self,
        py: Python<'_>,
        bucket: String,
        node_id: String,
        limit: usize,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let view = py
            .detach(move || store.neighbors(&bucket, &node_id, limit))
            .map_err(map_err)?;
        serde_json::to_string(&view).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn bucket_graph(&self, py: Python<'_>, bucket: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let graph = py
            .detach(move || store.get_bucket_graph(&bucket))
            .map_err(map_err)?;
        serde_json::to_string(&graph).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn epoch_snapshot(&self, py: Python<'_>, bucket: String, epoch: u64) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let snap = py
            .detach(move || store.get_epoch_snapshot(&bucket, epoch))
            .map_err(map_err)?;
        serde_json::to_string(&snap).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn restore_memory(&self, py: Python<'_>, bucket: String, memory_id: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let mem = py
            .detach(move || store.restore_memory(&bucket, &memory_id))
            .map_err(map_err)?;
        serde_json::to_string(&mem).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn get_distill_schedule(&self, py: Python<'_>) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let sched = py
            .detach(move || store.get_distill_schedule())
            .map_err(map_err)?;
        serde_json::to_string(&sched).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn set_distill_schedule(&self, py: Python<'_>, schedule_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let saved = py
            .detach(move || -> ruminex_core::Result<_> {
                let sched: ruminex_core::DistillSchedule = serde_json::from_str(&schedule_json)?;
                store.set_distill_schedule(sched)
            })
            .map_err(map_err)?;
        serde_json::to_string(&saved).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn list_distill_runs(&self, py: Python<'_>, limit: usize) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let runs = py
            .detach(move || store.list_distill_runs(limit))
            .map_err(map_err)?;
        serde_json::to_string(&runs).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (bucket, trigger = "manual".to_string(), min_core_hits = None, shed_after_misses = None, max_candidates = None, retire_unused = true))]
    fn distill(
        &self,
        py: Python<'_>,
        bucket: String,
        trigger: String,
        min_core_hits: Option<u64>,
        shed_after_misses: Option<u64>,
        max_candidates: Option<usize>,
        retire_unused: bool,
    ) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let rec = py
            .detach(move || {
                store.distill(
                    &bucket,
                    &trigger,
                    min_core_hits,
                    shed_after_misses,
                    max_candidates,
                    retire_unused,
                )
            })
            .map_err(map_err)?;
        serde_json::to_string(&rec).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn extractor_info(&self, py: Python<'_>) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let info = py.detach(move || store.extractor_info()).map_err(map_err)?;
        serde_json::to_string(&info).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn set_extractor_config(&self, py: Python<'_>, config_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let info = py
            .detach(move || -> ruminex_core::Result<_> {
                let cfg: ruminex_core::ExtractorConfig = serde_json::from_str(&config_json)?;
                store.set_extractor_config(cfg)
            })
            .map_err(map_err)?;
        serde_json::to_string(&info).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let stats = py.detach(move || store.stats()).map_err(map_err)?;
        serde_json::to_string(&stats).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn verify(&self, py: Python<'_>) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let report = py.detach(move || store.verify()).map_err(map_err)?;
        serde_json::to_string(&report).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn ingest_source(&self, py: Python<'_>, req_json: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let job = py
            .detach(move || -> ruminex_core::Result<_> {
                let req: ruminex_core::IngestSourceRequest = serde_json::from_str(&req_json)?;
                store.ingest_source(req)
            })
            .map_err(map_err)?;
        serde_json::to_string(&job).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (kind = None, limit = 50))]
    fn list_jobs(&self, py: Python<'_>, kind: Option<String>, limit: usize) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let parsed = match kind.as_deref() {
            Some("ingest") => Some(ruminex_core::JobKind::Ingest),
            Some("distill") => Some(ruminex_core::JobKind::Distill),
            Some("verify") => Some(ruminex_core::JobKind::Verify),
            Some("compact") => Some(ruminex_core::JobKind::Compact),
            Some("reembed") => Some(ruminex_core::JobKind::Reembed),
            _ => None,
        };
        let jobs = py
            .detach(move || store.list_jobs(parsed, limit))
            .map_err(map_err)?;
        serde_json::to_string(&jobs).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }

    fn get_job(&self, py: Python<'_>, job_id: String) -> PyResult<String> {
        let store = Arc::clone(&self.inner);
        let job = py
            .detach(move || store.get_job(&job_id))
            .map_err(map_err)?;
        serde_json::to_string(&job).map_err(|e| PyRuminexError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn run_cli(py: Python<'_>, args: Vec<String>) -> i32 {
    py.detach(move || ruminex_cli::run_from_args(args))
}

#[pymodule]
fn _ruminex(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeStore>()?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    m.add("RuminexError", py.get_type::<PyRuminexError>())?;
    m.add("NotFoundError", py.get_type::<PyNotFoundError>())?;
    m.add("CorruptDataError", py.get_type::<PyCorruptDataError>())?;
    m.add("InvalidInputError", py.get_type::<PyInvalidInputError>())?;
    Ok(())
}
